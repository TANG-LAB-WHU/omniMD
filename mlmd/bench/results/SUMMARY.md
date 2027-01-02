# Trainings of dpa1 without attention layers from omniMD's own start, against DeePMD-kit: not decided by the rule, 2027-01-02

Part of P4 of the [plan](../../PLAN.md#milestones-from-here). omniMD's GPU trainer and DeePMD-kit 3.1.3 each train dpa1 models without attention layers from their own start: their own fresh networks, their own statistics and their own order of the frames.
The [replays below](#replays-of-deepmd-kits-dpa1-trainings-without-attention-layers-met-in-the-three-cases-of-the-rule-2026-12-31) took these three from DeePMD-kit. The rule was closed by its hash before anything of it ran on the card.
The assistant wrote it and "the lead" closed it; both are sessions of the coding assistant. The maintainer has not reviewed it.

**The verdict of the rule is "not decided": omniMD's energy error for W is 1.054 times DeePMD-kit's, and its bounds of 0.994 and 1.103 hold both 1 and 1.10.** For both cases together neither "as good" nor "worse" is shown. W is not decided and H is "as good" by the rule, and the verdict of both together is "not decided".
The rule has no extension: the numbers of seeds were fixed by the plan, and none is added.

**Question.** With the same frames, settings and number of steps: are the test errors of models that omniMD trains from its own start as good as those of DeePMD-kit's models? "As good" means that the geometric mean over the seeds is shown, with 95% confidence for each of the four errors, to be less than 1.10 times DeePMD-kit's (the bound is taken at 96.5%, see below). The margin is that of M1.

| | W | H |
| --- | --- | --- |
| Data | DeePMD-kit's water | iteration 0 of the HAP pipeline, five elements |
| Frames trained / tested | 320 / 80 | 171 / 83 |
| What the test frames are | other frames of the simulation it was trained on | frames of the systems it was trained on |
| Steps, one frame each | 40,000 | 20,000 |
| Judged errors | energy, force | energy, force |
| Seeds a program | 76 (201 to 276) | 118 (201 to 318) |
| Control, omniMD with a quarter of the steps | 20 seeds (1001 to 1020), 10,000 steps | 20 seeds (1001 to 1020), 5,000 steps |

The settings are those of cases W and H of the replays, in float64. Case C of the replays is not part of the rule. W's test frames are as near to a training frame as the training frames are to one another (0.30 and 0.25 angstrom in the middle), so W's errors say how a model does between the frames it learned, not in water it has not seen.
Equal seeds do not give equal networks in the two programs, so the seeds are not pairs.

| | |
| --- | --- |
| omniMD | ff39ef0; trainer sha256 3f5ad166..., tester f6673e73... |
| DeePMD-kit | 3.1.3, image ID sha256:452bf3f7... |
| Machine | one RTX 4090, NVIDIA's driver 617.42 (asked after the runs), Windows 11; omniMD's programs run on Windows, DeePMD-kit in its container |
| Time | first check passed 2027-01-01, plan 2027-01-01, verdict 2027-01-02 |
| Files | [rule](dpa1-own-start-rtx4090-2027-01-02-rule.md), sha256 of the closed original 96b4ad2a64986a617a2784c6c815379c0ea9baedf8bc52a9cb1d0d37f00d2340; [record](dpa1-own-start-rtx4090-2027-01-02.json) with the energy and force error of every model over all test frames, the logarithms of those of the 388 judged trainings, the plan and the hashes |

**Compared on the host before any run.**

- Statistics and energy bias of the same frames: the widths differ by at most 8e-17, the biases by at most 4e-15 of the largest.
- The initial networks, 64 seeds of each program, array by array: 33 tests in W and 35 in H, smallest p 0.027 and 0.015, where a single test fails below 3e-4, which is 1% for all tests of a case together. These are not two results, since the fitting nets of W and H are the same numbers in each program. In one small array alone the tests see only a large difference of the spread (31% at 8 numbers).
- The order differs by design and has no limit. omniMD visits every frame of W 125 times and every frame of H 116 or 117 times, worked out from the trainer's shuffle; no run records it. DeePMD-kit did it 116 to 135 and 93 to 128 times in the two replayed trainings of each case. Both visit the systems in proportion to their frames.
- One known difference stays: DeePMD-kit has the prefactors of the loss in float32, omniMD in float64 (up to 6e-8).

**First check, on the card** (passed 2027-01-01; no judged run). One step at a rate of 1e-30 gives the start of omniMD's trainer, for the first seed of W and H and of case C of the replays: it is the one that the program of the host comparison makes from the same request, without any difference (limit 1e-15 of the largest number of an array). DeePMD-kit's networks drawn on the card are those of its three start models of the replays, without any difference (the same limit), and 64 more sets pass the tests above against omniMD's 64: smallest p 0.012 in W and 0.014 in H.

**Plan.** The first 20 seeds of each program and case gave the scatter of the logarithms and nothing else: no mean, no ratio. It sets the number of seeds. The plan of 2027-01-01 says "goes on", with 76 seeds of W and 118 of H for each program and a chance of 0.868 that all four errors come out as good if the programs are equal. It is the plan for 28 h, the last of the rule's three steps; 14 and 21 h gave less than 0.85.

| Scatter (standard deviation of the logarithm, both programs together) | W energy | W force | H energy | H force |
| --- | ---: | ---: | ---: | ---: |
| The plan, 20 seeds a program | 0.182 | 0.105 | 0.215 | 0.101 |
| Known before, a third program on the CPU, 90% interval | 0.119 [0.092, 0.174] | 0.085 [0.066, 0.124] | 0.22 [0.18, 0.30] | 0.104 [0.083, 0.140] |

These scatters are no result of the comparison. That of W's energy lies above the interval known before (16 seeds). The rule's own table of how often it gives each verdict was made with the older scatters, so its 89 to 90% for equal programs are not those of this run, and the rule has no such table with the new ones. The 0.868 is the plan's number: that all four errors pass at these scatters, as far as 20 seeds tell them, without the control and the runs that are not finite.

**Order of the runs.** Blocks of four seeds, W then H, the two programs in turn and omniMD first in every second block; then the control, the scores and `dp test`. 388 judged trainings, the first part among them, and 40 of the control, one at a time. The first 20 seeds count as judged runs too. Until the verdict nobody was to open a score or a curve. Nobody did, by what the sessions wrote down.

**How it is judged.** Every final model is scored by `omnimd-native-gpu-test`, for both programs: the energy error is the root mean square over all test frames of the error per atom, the force error that over all force components. On the logarithms, omniMD less DeePMD-kit, by Welch's t, each error has an upper bound at one-sided 96.5% and a lower bound at one-sided 99%.
It is "as good" if the upper bound is below 1.10; else "worse" if the lower bound is above 1; else "not decided". The upper bound is taken at 96.5% and not at 95% because the first 20 seeds are used twice and because omniMD alone could have a tail of bad seeds. All four errors must be as good; one that is worse is enough for "worse". Equal programs are called worse by an error in at most 4%.
The control must be seen in each case: in one and the same error worse than both programs' full runs, by lower bounds at one-sided 97.5%, which is 5% for the case. A run whose loss, model or test error is not a finite number is a result, is not repeated and is left out of the means; one such run of omniMD rules out "as good".

**The errors on the test frames.** Energies in meV per atom, forces in eV/angstrom, geometric means over the seeds. Both bounds are one-sided and of the ratio. *Scatter* and *skewness* are of the logarithms, omniMD's first.

| Case | Error | omniMD | DeePMD-kit | Ratio | Lower bound, 99% | Upper bound, 96.5% | By the rule | Scatter | Skewness |
| --- | --- | ---: | ---: | ---: | ---: | ---: | --- | ---: | ---: |
| W | energy | 1.375 | 1.305 | 1.054 | 0.994 | 1.103 | not decided | 0.159, 0.149 | +0.29, +0.74 |
| W | force | 0.1339 | 0.1301 | 1.029 | 0.989 | 1.062 | as good | 0.106, 0.104 | +0.46, +1.37 |
| H | energy | 14.46 | 15.01 | 0.963 | 0.893 | 1.022 | as good | 0.217, 0.278 | +0.45, +0.65 |
| H | force | 0.3287 | 0.3309 | 0.993 | 0.962 | 1.018 | as good | 0.109, 0.100 | +0.30, +0.20 |

| | W | H |
| --- | --- | --- |
| By the rule | not decided | as good |
| Runs not finite: omniMD, DeePMD-kit, control | 0 of 76, 0 of 76, 0 of 20 | 0 of 118, 0 of 118, 0 of 20 |
| Control over omniMD's full runs, energy and force | 1.97, 2.30 | 4.36, 2.32 |
| The smaller of its lower bounds, 97.5%, against the two programs, energy and force | 1.80, 2.16 | 3.33, 2.22 |
| Control seen | yes | yes |
| `dp test` against omniMD's tester, one seed, both models (bar 1e-6 of the value) | agrees | agrees |

**Runs that were not finite, by seed:** none.

**On the way.** All 388 judged trainings and the 40 of the control ran to their end the first time, and the display driver logged nothing in their time. Nor did the kernel log of Docker's virtual machine, where faults of the driver in the container would stand, show one; it was asked after the job had ended and before a session looked at a score or at the verdict.

### Not shown by these trainings

- A training from an own start with a virial term or with a neighbor list that is cut. For those there are the replays (case C) and the first check of the start.
- Attention layers; float32; batches of several frames; other lengths, cutoffs, slots or networks; `concat_output_tebd` off and a type embedding with a residual; for H, systems it was not trained on; for W, water that is not of the simulation it was trained on.
- Whether the models are good, how they behave in dynamics, and which of the three (networks, statistics, order) a difference would come from. H's 20,000 steps are a fifteenth of a training of the HAP pipeline, and no number here goes into the records of that project.
- The speed of the training. No time here is a result, and none is given.
- "As good" does not mean equal: up to the margin, worse is within it.

# Replays of DeePMD-kit's dpa1 trainings without attention layers: met in the three cases of the rule, 2026-12-31

Part of P4 of the [plan](../../PLAN.md#milestones-from-here). omniMD's GPU trainer repeats six whole trainings of DeePMD-kit 3.1.3, frame for frame:
it starts from DeePMD-kit's own start model and takes its frames in its order. The rule was closed by its hash before anything of it ran on the card.
The assistant wrote it and "the lead" accepted it; both are sessions of the coding assistant. The maintainer has not reviewed it.

**The training of dpa1 without attention layers follows DeePMD-kit's, from its start model and in its order of the frames, in the three cases of the rule.**
All three are "met": both final models have the same test errors within 1% for both seeds of each case, and a wrong order of the frames is seen. [What this does not show](#not-shown-by-these-replays) is as much a part of the result.

| | W | H | C |
| --- | --- | --- | --- |
| Data | DeePMD-kit's water | iteration 0 of the HAP pipeline, five elements | the systems of H with a virial label |
| Frames trained / tested | 320 / 80 | 171 / 83 | 127 / 83, 65 of them with a virial |
| Slots for neighbors (`sel`) | 120, more than any atom has | 212, more than any atom has | 60; 96% of the atoms in the trained frames and 90% in the tested ones have more neighbors, of which the nearest 60 stay |
| Types told to the embedding net | the neighbor's | the neighbor's and the center's; the type embedding has a trained bias | as H |
| Virial in the loss | no | no | 0.02, constant |
| Steps, one frame each | 40,000 | 20,000 | 5,000 |

All in float64, with a cutoff of 6 angstrom, embedding nets of 25, 50 and 100, a fitting net of 240, 240, 240, prefactors of 0.02 to 1 for the energy and 1000 to 1 for the force, and a learning rate that falls from 1e-3 to 4.3e-8 (W) or 3.7e-8 in 50 stages (`stop_lr` 3.51e-8 and 3e-8).
omniMD is 8b652a8, on one RTX 4090. [Rule](dpa1-replays-rtx4090-2026-12-31-rule.md), [record](dpa1-replays-rtx4090-2026-12-31.json) with every run, the displayed steps, the gradients and the hashes.

**The final models on the test frames.** The error of omniMD's model over that of DeePMD-kit's, minus 1; the bar was 1e-2. *Spread*: how far omniMD's three runs of a seed lie apart, one from the start model as it is (it is the one compared)
and two from it with every trained number changed by a relative 1e-14 and 1e-12. *Wrong order*: seed 1 with the steps after the first in another order. Energies and virials in meV per atom, forces in eV/angstrom.

| Case | Error | DeePMD-kit, seeds 1 and 2 | Seed 1 | Seed 2 | Spread, seeds 1 and 2 | Wrong order |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| W | energy | 1.681, 1.504 | 2.0e-7 | -4.3e-4 | 3.4e-9, 2.8e-6 | -12.6% |
| W | force | 0.1276, 0.1437 | -9.3e-8 | -1.7e-4 | 1.8e-9, 4.4e-7 | 8.8% |
| H | energy | 13.87, 11.31 | 3.8e-7 | -2.7e-5 | 9.8e-11, 6.3e-10 | -22.7% |
| H | force | 0.3153, 0.3245 | 2.2e-7 | -5.4e-6 | 1.3e-10, 1.5e-10 | -14.1% |
| C | energy | 76.47, 51.52 | 4.6e-8 | 5.4e-6 | 2.4e-10, 1.2e-8 | 64.6% |
| C | force | 0.8484, 0.8370 | 2.5e-9 | -5.3e-7 | 2.2e-11, 9.8e-10 | -6.6% |
| C | virial | 192.8, 240.3 | 7.2e-10 | 1.3e-5 | 7.6e-11, 2.6e-8 | -12.7% |

- **DeePMD-kit's error lies outside omniMD's three in all 14 comparisons,** and the difference is larger than the spread every time, 9.5 to 44,000 times. So the two programs are not the same to rounding.
  One difference between them is known and stays: DeePMD-kit rounds the prefactors of the loss to float32, which moves them by up to 6e-8, and omniMD does not (item 1 of the [section on methane](#replays-of-deepmd-kits-methane-runs-nopbc-the-same-one-seed-of-ch4-not-2026-12-22)). Whether it is the cause was not tested.
- **The control sees a wrong order** in all seven errors of seed 1, by 6.6 to 65%. It shows that the order matters to the result. It does not show which order is better: five of the seven errors get smaller by it.

**On the way, seed 2 parts from DeePMD-kit in all three cases and comes close to it again.** DeePMD-kit logs its errors on the frame of every hundredth of the run, with three digits. Counted is a value of omniMD that does not round to the logged one; steps are counted as DeePMD-kit does, from 1 (the record counts from 0):

| | Values apart | First at step | Last at step | Of these the largest in energy (eV per atom) |
| --- | ---: | ---: | ---: | --- |
| Seed 1 of W, H and C | 0 of 202, 0 of 202, 0 of 303 | - | - | - |
| W, seed 2 | 75 of 202 | 1,600 | 40,000, the last one | step 2,400: 0.0366 against 0.0786 |
| H, seed 2 | 20 of 202 | 1,400 | 17,600 of 20,000 | step 2,000: 0.0712 against 0.0725 |
| C, seed 2 | 9 of 303 | 850 | 3,650 of 5,000 | step 1,100: 0.01242 against 0.0123 |

In W the energy is still apart at the last step, 0.000247 against 0.000249 eV per atom, the force for the last time at step 27,600. At step 2,400 of W the force error of the frame is 0.2206 against 0.204 eV/angstrom (8% more). The energy error of one frame can be close to zero, so a percentage says little there: the largest ratio of W, 3.1 at step 36,800, is 5.6e-6 against 1.8e-6 eV per atom.
omniMD's own runs stay together there: with a start changed by 1e-12 the energy error at step 2,400 is 0.0369. The rule judges the final models only, so the verdicts do not depend on this. Why seed 2 parts and seed 1 does not was not looked at.
At the end of seed 2 the numbers of the fitting net differ from DeePMD-kit's by 6.9e-5 (W), 5.8e-6 (H) and 2.6e-7 (C) on average, and in seed 1 by 3.5e-8, 9.0e-8 and 4.7e-10.

**The checks beside it.**

- The gradient of the first step, array by array, at the start model of each of the six runs: the largest difference is 1.7e-13 of the largest entry of the array (bar 1e-9), with the prefactors rounded in both programs.
- `dp test` of DeePMD-kit, on the CPU, gives the errors that omniMD's test program gives, for DeePMD-kit's models and for omniMD's six exported ones, system by system: the largest difference is 4.4e-7 of the value (bar 1e-6).
- All 27 trainings and replays ran to their end the first time; none was repeated or left out, and the display driver logged nothing in their time.
- Before them a run of 200 steps for each case, with a third seed that was never to be judged, tested the tools.

### Not shown by these replays

- Attention layers.
- What has at most the tests on single frames: fewer slots than neighbors at another number of slots than 60, a type embedding with a residual (its length equal to the number of types or twice that), `concat_output_tebd` off, timesteps in the embedding net, frames without a cell, several frames a step,
  float32, a virial weight that changes during the training, and systems with and without a virial in one training with the virial term.
- omniMD's own fresh networks, statistics and order of the frames. No whole training of dpa1 had been started from them by then. The trainings that were, later, are in [the record of 2027-01-02](#trainings-of-dpa1-without-attention-layers-from-omnimds-own-start-against-deepmd-kit-not-decided-by-the-rule-2027-01-02).
- Whether the trained models are good. 20,000 steps are a fifteenth of a training of the HAP pipeline, and no number here goes into the records of that project.
- That a model like C's is any good: after their 5,000 steps DeePMD-kit's models had hardly learned the forces (0.75 and 0.82 against 0.87 eV/angstrom for zero forces) and their virials were worse than zero (193 and 240 against 153 meV per atom), on the 65 test frames of the systems they were trained on. What the replays show is: "The training of dpa1 without attention layers follows DeePMD-kit's, from its start model and in its order of the frames, in the three cases of the rule." It does not say that such a model is good.
- The speed of the training. No time measured here is a result, and none is given.

# omniMD and DeePMD-kit timed in turn, 2026-12-30

Unit 8 of the [plan](../../PLAN.md#next-units): the comparison with DeePMD-kit again, since that of
[2026-11-22](#omnimd-and-deepmd-kit-timed-in-one-session-2026-11-22) predates #43 to #52, and for the first time the dynamics of a trained
model in the same session. The rule was closed by its hash before the session. The assistant wrote it and "the lead" accepted it;
both are sessions of the coding assistant. The maintainer has not reviewed it. It set no bar: the new numbers replace those of the
top-level README whichever way they go.

| | |
| --- | --- |
| Session | 2026-12-30 23:30 to 2026-12-31 01:09, once; ended "complete"; its three blocks A, B and C count and all 52 cases are measured |
| omniMD, new | baa9db4 (after #78, #79 and #81); evaluator sha256 938a5869..., engine 1b15ab52... |
| omniMD, older | the build that the comparison of 2026-11-22 timed, 04ac051; sha256 e06fc6c2... |
| DeePMD-kit | 3.1.3, image ID sha256:452bf3f7..., LAMMPS 29 Aug 2024; the PyTorch backend in A and B, TensorFlow in C |
| Machine | one RTX 4090, NVIDIA's driver 617.42 (as on 2026-11-22), i9-14900K, Windows 11, Docker Desktop |
| Files | [record](omnimd-deepmd-in-turn-rtx4090-2026-12-30.json), [report](omnimd-deepmd-in-turn-rtx4090-2026-12-30-report.md), [manifest](omnimd-deepmd-in-turn-rtx4090-2026-12-30-manifest.json), [all starts](omnimd-deepmd-in-turn-rtx4090-2026-12-30-starts.txt), [rule](omnimd-deepmd-in-turn-rtx4090-2026-12-30-rule.md), [amendments](omnimd-deepmd-in-turn-rtx4090-2026-12-30-amendments.md) |

**How.** `timings_in_turn.py` ([method](../README.md#both-engines-in-one-session)) let the programs take turns: new, older, DeePMD-kit, new again, every other round
backwards; new again against new is the control. In C the older build is left out and DeePMD-kit has two slots. A and C had five rounds, B three. An omniMD sample of A
and B is one process of about two seconds of evaluations, one of DeePMD-kit a LAMMPS run of about 5 s, but of at least 50 steps (13 s for se_e2_a at 12,288 atoms in float64 with nets, 10 s for se_e3 at 1,536), after 20 untimed ones,
with the atoms held, in a container of its own; in
C omniMD makes 11,000 steps and LAMMPS, after 500 untimed ones, about 30 s of them. A watcher looked at the machine every 5 s, and a sample that something disturbed was
thrown away for the reasons of the rule and no other, never for its time. "Faster" and "slower" are said only beyond 2% (5% up to 224 atoms) and beyond twice the control.

**A and B, water, untrained models:** ms per evaluation, least (median), and DeePMD-kit's time over that of the new build by the least (by the medians). No two ratios of a case are more than 5% apart.

| model | atoms | precision | embedding | DeePMD-kit | omniMD | ratio | omniMD, older build | new against older |
|---|---:|---|---|---:|---:|---:|---:|---|
| se_e2_a | 192 | float64 | nets | 9.97 (10.1) | 1.10 (1.10) | 9.1 (9.2) | 1.15 (1.15) | -4.1%, no change shown |
| se_e2_a | 192 | float64 | tables | 7.74 (7.81) | 0.631 (0.632) | 12.3 (12.4) | 0.675 (0.679) | -6.5%, faster |
| se_e2_a | 192 | float32 | nets | 7.97 (8.06) | 0.220 (0.222) | 36.3 (36.4) | 0.231 (0.236) | -4.7%, no change shown |
| se_e2_a | 192 | float32 | tables | 6.86 (6.92) | 0.164 (0.166) | 41.7 (41.7) | 0.172 (0.173) | -4.6%, no change shown |
| se_e2_a | 1,536 | float64 | nets | 36.8 (37.1) | 7.46 (7.50) | 4.9 (4.9) | 7.78 (7.79) | -4.2%, faster |
| se_e2_a | 1,536 | float64 | tables | 19.1 (19.3) | 3.89 (3.91) | 4.9 (4.9) | 4.20 (4.20) | -7.2%, faster |
| se_e2_a | 1,536 | float32 | nets | 10.3 (10.5) | 1.10 (1.10) | 9.4 (9.5) | 1.14 (1.14) | -3.4%, faster |
| se_e2_a | 1,536 | float32 | tables | 7.50 (7.55) | 0.508 (0.512) | 14.8 (14.8) | 0.577 (0.583) | -12.1%, faster |
| se_e2_a | 12,288 | float64 | nets | 258 (259) | 57.9 (58.2) | 4.5 (4.5) | 60.6 (60.7) | -4.4%, faster |
| se_e2_a | 12,288 | float64 | tables | 108 (108) | 29.5 (29.6) | 3.7 (3.7) | 32.1 (32.2) | -8.1%, faster |
| se_e2_a | 12,288 | float32 | nets | 55.6 (56.1) | 6.65 (6.66) | 8.4 (8.4) | 7.07 (7.10) | -6.0%, faster |
| se_e2_a | 12,288 | float32 | tables | 23.4 (23.4) | 2.18 (2.19) | 10.7 (10.7) | 2.90 (2.90) | -24.7%, faster |
| se_e2_a | 98,304 | float64 | nets | - | 462 (462) | - | 482 (483) | -4.1%, faster |
| se_e2_a | 98,304 | float64 | tables | - | 233 (234) | - | 255 (255) | -8.3%, faster |
| se_e2_a | 98,304 | float32 | nets | - | 52.4 (52.4) | - | 56.1 (56.1) | -6.6%, faster |
| se_e2_a | 98,304 | float32 | tables | - | 17.0 (17.1) | - | 23.2 (23.2) | -26.6%, faster |
| se_e3 | 192 | float64 | nets | 82.2 (82.3) | 8.56 (8.57) | 9.6 (9.6) | 8.55 (8.59) | +0.2%, no change shown |
| se_e3 | 192 | float64 | tables | - | 1.05 (1.05) | - | 1.06 (1.06) | -0.5%, no change shown |
| se_e3 | 192 | float32 | nets | 25.0 (25.0) | 1.80 (1.80) | 13.9 (13.9) | 1.80 (1.81) | 0.0%, no change shown |
| se_e3 | 192 | float32 | tables | - | 0.387 (0.391) | - | 0.391 (0.400) | -1.1%, no change shown |
| se_e3 | 1,536 | float64 | nets | - | 64.2 (64.3) | - | 64.3 (64.4) | -0.2%, no change shown |
| se_e3 | 1,536 | float64 | tables | - | 6.16 (6.17) | - | 6.22 (6.23) | -0.9%, no change shown |
| se_e3 | 1,536 | float32 | nets | 192 (192) | 12.2 (12.2) | 15.7 (15.7) | 12.3 (12.3) | -0.3%, no change shown |
| se_e3 | 1,536 | float32 | tables | - | 2.08 (2.09) | - | 2.13 (2.14) | -2.3%, faster |
| se_e3 | 98,304 | float32 | nets | - | 757 (758) | - | 761 (762) | -0.5%, no change shown |
| se_e3 | 98,304 | float32 | tables | - | 127 (127) | - | 131 (131) | -3.5%, faster |
| hybrid | 192 | float32 | nets | 9.83 (9.84) | 0.275 (0.275) | 35.7 (35.7) | 0.278 (0.279) | -1.1%, no change shown |
| hybrid | 192 | float32 | tables | 7.98 (8.30) | 0.208 (0.208) | 38.4 (39.8) | 0.211 (0.212) | -1.6%, no change shown |
| hybrid | 1,536 | float32 | nets | 12.4 (12.6) | 1.28 (1.30) | 9.7 (9.7) | 1.31 (1.31) | -1.9%, no change shown |
| hybrid | 1,536 | float32 | tables | 9.17 (9.31) | 0.781 (0.783) | 11.7 (11.9) | 0.825 (0.830) | -5.4%, faster |
| hybrid | 12,288 | float32 | nets | 67.7 (68.8) | 7.80 (7.81) | 8.7 (8.8) | 8.28 (8.30) | -5.8%, faster |
| hybrid | 12,288 | float32 | tables | 30.9 (31.3) | 4.16 (4.17) | 7.4 (7.5) | 4.62 (4.64) | -9.9%, faster |
| hybrid | 98,304 | float32 | nets | - | 61.2 (61.2) | - | 65.5 (65.6) | -6.5%, faster |
| hybrid | 98,304 | float32 | tables | - | 32.5 (32.5) | - | 36.8 (36.9) | -11.7%, faster |
| hybrid_e3 | 192 | float32 | nets | 11.2 (11.6) | 0.412 (0.420) | 27.1 (27.7) | 0.417 (0.420) | -1.1%, no change shown |
| hybrid_e3 | 192 | float32 | tables | - | 0.231 (0.231) | - | 0.238 (0.239) | -2.9%, no change shown |
| hybrid_e3 | 1,536 | float32 | nets | 32.9 (33.0) | 2.45 (2.46) | 13.4 (13.4) | 2.48 (2.49) | -1.1%, no change shown |
| hybrid_e3 | 1,536 | float32 | tables | - | 0.797 (0.816) | - | 0.865 (0.866) | -7.9%, faster |
| hybrid_e3 | 12,288 | float32 | nets | - | 16.8 (16.8) | - | 17.2 (17.2) | -2.6%, faster |
| hybrid_e3 | 12,288 | float32 | tables | - | 4.08 (4.09) | - | 4.79 (4.81) | -14.9%, faster |

- **Ratios.** A: 4.5 to 36 with the nets, 3.7 to 42 with tables. B: 7.4 to 38. At 192 atoms most of a DeePMD-kit step with se_e2_a and with the two hybrids does not depend on the
  number of atoms, so the largest of these say little about the arithmetic (with se_e3 alone nearly all of the step grows with them).
  From 192 to 1,536 atoms DeePMD-kit's float32 step grows by 29% with the nets and 9% with tables for se_e2_a, 26 and 15% for the hybrid without se_e3, so the ratios there still carry some of this.
  The card also ran slower under DeePMD-kit in float32 with these two models: 2,520 MHz at 192 atoms and for se_e2_a with tables at 1,536, about 2,670 for that hybrid with tables at 1,536, against 2,760 under omniMD.
  There is no one number for "omniMD".
- **The new build against the older one:** faster in 23 of the 40 cases, no change shown in 17, slower in none.
- **Against 2026-11-22** the older build took 5.3 to 11.9% less time in all 40 cases, and DeePMD-kit 2.4 to 12.0% less in its 23 (for one of them that is no change by the
  limits). That is what the day, the driver and the changed protocol do together (NVIDIA's driver has the same version, 617.42, on both days; the program that takes the times is a new one): a container for each case, about 5 s of steps for DeePMD-kit, a sample thrown away at the head of each slot, the watcher.
  Which of them it was is not known. So a time of that day beside one of this session shows no progress; the older build beside the new one does.
- **Not run again:** DeePMD-kit at 98,304 atoms (se_e2_a and the hybrid out of memory on 2026-11-22, se_e3 stopped with a TorchScript error on 2026-11-15), its se_e3 in float64 at 1,536 (no result within 1,500 s on 2026-11-22) and its hybrid with se_e3 at 12,288 (none within 300 s on
  2026-11-16). Its tables of se_e3 do not reproduce its own nets (2026-11-16) and were never a baseline.

**C, dynamics of a trained model** (the first of the HAP pipeline's iteration-4 models, not production-qualified), NVT at 300 K, steps of 0.5 fs: ms per step, least (median).

| atoms | precision | embedding | DeePMD-kit, skin 0 | DeePMD-kit, skin 2 | omniMD | ratio to skin 2 | omniMD, ns per day |
|---:|---|---|---:|---:|---:|---:|---:|
| 88 | float64 | nets | 10.4 (10.7) | 10.0 (10.1) | 0.612 (0.613) | 16.4 (16.6) | 70.6 |
| 88 | float64 | tables | - | - | 0.356 (0.360) | - | 121.3 |
| 88 | float32 | nets | - | - | 0.155 (0.156) | - | 278.2 |
| 88 | float32 | tables | - | - | 0.130 (0.131) | - | 332.3 |
| 169 | float64 | nets | 13.8 (13.9) | 13.1 (13.3) | 1.09 (1.09) | 12.1 (12.2) | 39.8 |
| 169 | float64 | tables | - | - | 0.645 (0.653) | - | 67.0 |
| 169 | float32 | nets | - | - | 0.206 (0.208) | - | 209.3 |
| 169 | float32 | tables | - | - | 0.163 (0.164) | - | 265.2 |
| 224 | float64 | nets | 12.7 (12.8) | 12.0 (12.0) | 1.32 (1.32) | 9.1 (9.1) | 32.6 |
| 224 | float64 | tables | - | - | 0.665 (0.675) | - | 65.0 |
| 224 | float32 | nets | - | - | 0.243 (0.254) | - | 177.9 |
| 224 | float32 | tables | - | - | 0.181 (0.182) | - | 238.0 |

- The ratio is that of the row of DeePMD-kit that is faster by the least, as the rule fixed before any number of the unit: skin 2 at all three sizes.
- DeePMD-kit runs the frozen TensorFlow graph with float64 nets. It can compress such a graph, which was neither timed nor checked, so C compares nets with nets and is
  not DeePMD-kit's fastest possible setting; omniMD's rows with tables or in float32 have no counterpart and no ratio.
- In the one run of each size that was looked at (float64 with tables, 221 frames, every 50th step) no frame left the tables. The other runs, all those in float32 among them, were not looked at,
  and the engine does not say when a step leaves them. Of the skins only 0, as in the HAP runs, and 2 angstrom, LAMMPS' default, were timed.

**The checks.** Before the times, both builds met the limits of the rule in energy and forces against DeePMD-kit's CPU float64 result on water at 192 and 1,536 atoms (se_e3 at 192 only), and the new build
over 83 frames of HAP too. DeePMD-kit's own runs on the card met them in the total energy that LAMMPS prints, at the same sizes of water and for the three frames of C; their forces were not compared.
For 12,288 and 98,304 atoms, and for se_e3 at 1,536, there is no such reference. The new build's float64 forces are within 2.5e-16 eV/angstrom with the nets and 3.0e-13 with tables on water, and within 5.5e-13 and 7.8e-11 on HAP; in float32 within
4.0e-8 on water and 6.5e-6 on HAP. The controls lay between -0.9% and +1.2%. A median was at most 4.8% above its least.

**What was thrown away.** 699 of 755 samples count. 54 were thrown away as planned, at the head of a slot or of a repeat. Two more were lost
because other programs took more than 1.5 processors for 10 s (C, round 1, skin 2, 88 atoms; C, round 3, new build, 224 atoms, float32 with tables) and repeated once, with
success; one of the 54 fell into the second of these loads. The one pause and three disturbed runs belong to the pilot, before the first sample. Docker gave no answer in 14 looks, and each time a later answer showed nothing.

**Times seen before the session.** The rule wanted none seen before it was closed, and that did not hold. On 2026-12-30 logs and notes of the preparation had the clock, or the number or the load of looks, beside a fixed
amount of work, so coarse bounds of times followed from them. The lead session took one (omniMD at 88 atoms, float64 nets), and the assistant one of a
whole look, start of the program included (se_e2_a, 98,304 atoms, float64 nets, both builds together), and was given that and one for DeePMD-kit at 12,288 atoms by a model it had asked to review.
Cases, rounds and ratios were fixed before; the changes to the watcher of that day came after such logs, and the condition that decided the third amendment was set by the lead after it had taken its bound; it rests on the load of Windows' own
process `System` alone. All of them hold for all programs alike. The head of the rule and the amendments tell it in full. After the session, and before the report was made,
the lead session opened the record through a program that prints counts and no times.

**Not alike,** beside what stands above: the list is in the [report](omnimd-deepmd-in-turn-rtx4090-2026-12-30-report.md), last section. The points that weigh most:
- With the atoms held LAMMPS never rebuilds its list, which reaches out to 8 angstrom in A and B; omniMD searches the neighbors in every evaluation.
- DeePMD-kit runs in Docker's Linux machine, held to no cores, omniMD on Windows on the performance cores. In A and B DeePMD-kit was run in one way only, so these
  too are not shown to be its fastest setting. The newer 3.2.0 was not timed.
- omniMD's tables are short for the untrained nets of A and B: 178 pieces in float32 for A against 5,659 for the model of C. No ratio with tables exists for a trained model.
- In C the thermostats differ (Nose-Hoover, CSVR), and omniMD writes a frame every 50 steps where LAMMPS writes one line.
- **The two float32.** DeePMD-kit computes geometry, networks and forces in float32 and sums energy and virial in float64. omniMD keeps geometry and the sums that give energy, forces and virial in float64; its networks, the
  stored environment rows and the descriptor, whose sums over the neighbors are part of it, are float32. The rule, the report and the section of 2026-11-22 below say that omniMD keeps "sums" in float64, which is too wide.

**To print the report again:** `python mlmd/bench/timings_report.py mlmd/bench/results/omnimd-deepmd-in-turn-rtx4090-2026-12-30.json` at 80d2da3, the commit of #94 that brings the record; its programs are those of 9ce8412,
which printed the report. The programs need CRLF line ends, as in a fresh clone made with `git clone -c core.autocrlf=true`, since the hashes in the manifest are of such files; setting it in a clone that has LF does not rewrite the files already there.
With LF the program refuses the record. So does every later one: the sentence on
the two float32 has been corrected in it since. In the repository the files have LF line ends, and the rule is a copy in which
two passages that have to do with the user's use of the computer have been replaced and marked. The originals have these sha256 (record, manifest and report with
CRLF, amendments and starts with LF; that of the rule is of the closed original): record 2fc306b5a01158c88dddd55ac175c9fd805366c6990d2b566a382152bc3ff3c3, manifest 910f79a73b32c68c94ad16cf84e18427dd4adc8fc3b398e0b18438b772df25d0, report
687afae920bb1f1d95838d50892a24731552048451713a46e70e5f1f4ffb9677, rule 92d8000ee064445a166d3c473435327e2ce554d67c9357bc886f3dd510f3ce27, amendments 358cc9378232e5d5c628e5644522a79d7eee7e44b7f1463dbff7ef250a238362, starts 8b81807ea0a0d0677305644a59d07b42deab9aeb41ee8d8a5ef7958be1c3366e.
Of what rule and amendments name, only the files linked above and the programs, documents and results under `mlmd/` are in the repository; the notes, logs and scripts of the preparation, the case files and the HAP model are not.

# 1 ns of HAP in LAMMPS and in the native engine: the same ensemble by the rule, the O-H stretch open, 2026-12-29

P3 of the [plan](../../PLAN.md#milestones-from-here). One se_e2_a model, trained from scratch by omniMD on the training data of the HAP pipeline
(2,808 frames, 862 of them of hydroxyapatite, with water and CO2 or without) and exported to DeePMD-kit, moves 88 atoms of hydroxyapatite at 300 K for 1 ns in LAMMPS (`pair_style deepmd`) and in
`omnimd-mlmd`. The rule with its margins was frozen by its hash before the first run it judges; an amendment
of 2026-12-28 changed when runs may start, no margin and no analysis.

**Met: 19 of 19 quantities the same, Nose-Hoover not tested; O-H stretch energy open: LAMMPS 0.81 of kT in three runs, omniMD 1.00.**

This says that two programs sample the same ensemble of one model within the margins. The model is not qualified for
production (force error 0.098 eV/angstrom over 291 validation frames), and nothing about hydroxyapatite follows. Agreement of the
O-H vibration is not claimed.

| | |
| --- | --- |
| Programs | LAMMPS 29 Aug 2024 with DeePMD-kit 3.1.3; omniMD bb74fa0; RTX 4090 |
| Thermostat | CSVR in both, 50 fs, on 261 degrees of freedom; 0.5 fs steps |
| Length | 2,100,000 steps a run, the first 100,000 cut, a sample every 100 |
| LAMMPS | 3 runs, one after the other |
| omniMD | 8 runs in float64 (judged), 8 in float32 with tables; 8 more with a time constant of 200 fs; controls at 303 and 320 K, 8 runs each |

LAMMPS minus omniMD in float64 ([all pairs](hap-1ns-comparison-rtx4090-2026-12-29.csv), [every run](hap-1ns-runs-rtx4090-2026-12-29.csv)):

| Quantity | Difference (95%) or distance | Margin |
| --- | ---: | ---: |
| Mean temperature | -0.25 ± 0.47 K | 1.5 K |
| Mean potential energy | -0.001 ± 0.066 meV/atom | 0.19 meV/atom |
| Its standard deviation | -0.3 ± 0.8% | 3% |
| Its distribution, largest distance of the cumulative curves | 0.004 | 0.03 |
| RDFs of the ten pairs, share of pairs in another place | 0.04 to 0.25%; H-H 0.54% | 0.5%; H-H 1.0% |
| Longest P-O, nearest fifth O of a P (as the distribution above) | 0.005, 0.005 | 0.04, 0.03 |
| Longest and shortest O-H (the same) | **0.091, 0.082** | 0.10 |
| Bond alarms | none in 3 ns, none in 8 ns | |

- **The checks beside it hold.** On 106 frames of each of the 3 LAMMPS runs both programs give the same energy (2.5e-13 eV/atom) and forces (1.7e-13
  eV/angstrom). On as many of each of the 8 omniMD runs in float64 the forces the run used, eight replicas at a time, are those omniMD gives for
  the frame alone (1.2e-14). No run became unstable, no neighbor was dropped, the conserved energy drifts by less than 1e-4 meV/atom/ps, and each engine meets the
  canonical law of the kinetic energy by itself. omniMD against itself passes every quantity in all 56 divisions of its runs.
- **The analysis can see a difference:** 3 K more show in the mean temperature and energy, 20 K more in eight of the ten RDFs. The RDFs do not see 3 K.
- **float32 with tables** gives the same answers against float64 and against LAMMPS (reported, not judged).
- **No alarm** in 3 and 8 ns allows up to 1 alarm per ns in LAMMPS and 0.4 in omniMD (95%).

**What is open: the O-H stretches.** The two O-H rows are near their margin, and both come from one thing. The energy of the four O-H stretches over kT is 0.70, 1.06 and
0.67 in the three LAMMPS runs (from the distances; from the velocities in the restart files 0.75, 1.05 and 0.63). For the kinetic part the exact value is 1 whatever the model; omniMD meets it (1.004 ± 0.024 in float64, 0.995 ± 0.017 over the 32 runs with 50 fs; ± one standard error). By the scatter of omniMD's runs the mean of
LAMMPS is about three standard errors low: 0.1 to 1% by chance, about 1 to 10% after allowing for the choice of this quantity among 18. By the scatter of its own three runs the chance is about 30%.
So neither chance nor a difference is shown. The rows only exclude stretches more than about a quarter colder or about a third hotter than omniMD's. Looked at after the verdict; no cause was found.

**Single steps of LAMMPS were checked the same day, under a rule of its own.** Two pieces of 4,000 steps, repeated from restart files of the first run (where its O-H energy was lowest) and the second with every step written,
are velocity Verlet times one CSVR factor for all atoms: positions to 4e-15 angstrom, velocities to 9e-14 angstrom/ps, the factor to 3e-15 of the formula with LAMMPS' own random numbers. They stay on the path of the
judged runs. A factor for hydrogen alone that is off by 1e-6 in one step is seen. So no fault of the steps was found that could explain the low O-H energy; whether it is chance stays open. The third run was not looked at.

Speeds are not part of the result and not a timing: part of the first LAMMPS run stood beside other work. The timings are in the sections below.

# Replays of DeePMD-kit's methane runs: `nopbc` the same, one seed of `ch4` not, 2026-12-22

The [comparison below](#training-against-deepmd-kit-on-its-own-examples-m1-missed-by-its-rule-the-training-step-the-same-for-water-2026-12-22)
replayed water only. Here omniMD (06cf919) replays the four DeePMD-kit runs of
each methane case over their full length: DeePMD-kit's initial model, its
frames batch by batch, its schedule and loss, float64. The criterion, written
before any replayed step: both final validation errors within 1% of the
DeePMD-kit run's in all four seeds, case by case, and a replay with the steps in
a wrong order must miss it. **The verdict of M1, missed, is not changed.**

Relative difference of the final errors, omniMD's replay over the DeePMD-kit run:

| Case | What it adds to water | Seed | Energy | Force | By the rule |
| --- | --- | --- | ---: | ---: | --- |
| `nopbc`, 40,000 steps | 4 frames a step, no cell, three systems of 7, 8 and 10 atoms | 1 | 6.6e-5 | 1.9e-5 | **the same** |
|  |  | 2 | -2.0e-4 | -1.6e-4 |  |
|  |  | 3 | -1.1e-5 | -3.6e-6 |  |
|  |  | 4 | 9.8e-5 | -6.7e-6 |  |
|  |  | 1, wrong order | 10% | -0.2% | seen |
| `ch4`, 10,000 steps | 7 frames a step, a net per pair of types | 1 | -3.4e-8 | -4.0e-8 | **not the same** |
|  |  | 2 | **9.8%** | **11.5%** |  |
|  |  | 3 | 2.3e-7 | 2.1e-7 |  |
|  |  | 4 | 5.2e-9 | 3.5e-9 |  |
|  |  | 1, wrong order | -17% | -9% | seen |

About 100 steps of every `nopbc` run have one frame instead of four (the last
batch of a system); they were replayed as that frame four times. The errors
DeePMD-kit displays (three digits, every 80 steps) agree there to the printed digits for the first
1,300 steps or more; then differences of up to 9 units of the last digit appear in all four seeds and,
after the second eighth of the run, grow no further. They do not start at the one-frame batches. In
seed 2 of `ch4` the displayed errors part at step 239.

**Why seed 2 of `ch4` parts: the run forks, and a change in the 14th digit decides the branch.** Looked at in
seven parts, each with a rule written before its runs. Two looks at files came in between under no
rule: at the first gradients, which found item 1, and at the distances of the full runs, for
which the search went on after its fifth rule had called it ended. All of it is after the fact and none of it
changes the table. Distances are rms over all 1,027,082 trained numbers. "The scratch build" is
omniMD with the prefactors of the loss rounded as DeePMD-kit does (item 1).

1. *One difference between the programs was found.* DeePMD-kit 3.1.3 multiplies the
   prefactors of the loss with a NumPy float32 flag (`find_energy`, `find_force`), and with the NumPy 2.4 of its image
   the product is float32; omniMD keeps float64. At the first step that is 2.2e-8 of the energy
   term. A scratch build of omniMD that rounds the same way gives DeePMD-kit's
   first gradient to 4e-16 and 7e-16 (rms over rms, seeds 1 and 2),
   and its parameters after 400 steps to 2e-16 in seed 1 and 2.6e-10 in seed 2.
2. *The replay's recipe brought another in.* The initial model was saved after a step at a learning
   rate of 1e-12, and Adam's first step moves every number by the learning rate. The recipe now uses
   1e-30. From that exact start seeds 1, 3 and 4 end within 1.6e-8 of DeePMD-kit, seed 2 at
   -2.9% (energy) and -1.9% (force), and with the prefactors rounded too at +16 and +13%: still outside.
3. *Seed 2 amplifies.* Up to step 1000 the distance of that build from DeePMD-kit stays 15 to 19 times what another order of
   the frames within each step makes of omniMD against itself: both grow together, from 2.4e-12 at step 100 to 1.8e-5 at
   step 1000, and nothing new enters. Seed 1 does not amplify so: over the steps 20 to 400 a
   change grows twice there, 57,000 times in seed 2.
4. *Near step 1000 the run forks.* Changes that are small enough stay small: another order of the frames
   ends within 0.02%, and DeePMD-kit's own repeat of the run within 0.003%. Larger ones go on to
   another end. The scratch build started from numbers changed once by a relative 1e-14, four draws:
   all four end 11 to 14% from the unchanged run and within 0.5% of DeePMD-kit's errors, their
   parameters 7e-6 to 1.5e-4 from DeePMD-kit's, the unchanged run's 1.1e-3. Of two draws of
   1e-15 one stays (0.02%) and one goes over (14 and 12%).

So a change in the 14th digit moves that build in seed 2 as far as it was from DeePMD-kit, and to
DeePMD-kit's end. omniMD as it is (float64 prefactors) is kept from it by the prefactors: from the exact start it ends
-2.9 and -1.9% away, whatever the rounding, and a change of 1e-12, about what the
prefactors make by step 20, moves its end by 12 and 9%. By the rule of the last part the miss is **explained**; the parts before it ended
"not explained", "not confirmed", "amplification, no defect shown", "not explained" and "open", part
five having no criterion. The verdict of `ch4` stays: its rule asked for 1% in all four seeds.

omniMD's prefactors were left in float64 (confirmed by the maintainer on 2026-12-22): the difference is far below what a seed or
the order of the frames does, and float64 is what the input says.

**What this shows.** The training step for batches of several frames of one system, for frames without a
cell and for runs over several systems is DeePMD-kit's by the criterion. For nets per pair of types
three full runs agree, and the fourth differs by no more than a change in the 14th digit makes once the prefactors are the same. No defect of
omniMD was found.

The maintainer accepted the training on these replays and those of water on 2026-12-22. M1 stays
missed by its rule, and no further seeds are run.

**Not shown.** DeePMD-kit draws every batch from one system; omniMD's own runs mix the
systems within a batch, which has no counterpart to replay. No virial term, no float32
networks. The judged replays of water and of both cases here used the 1e-12 start. The changes of 1e-14 were
made in the scratch build only, not in omniMD as it is. Where the 1e-4 of
`nopbc` come from was not looked at.

`bench/deepmd_replay.py` gained the batches; its test (`bench/test_deepmd_replay.py`, in CI, no device)
replays a stand-in for the trainer and must see a wrong order, two steps exchanged and one short batch
filled wrongly. A record of another run is now taken only when the settings its order follows from agree;
with validation data `disp_freq` is one of them, which the first try of part one ran into. The rules, all numbers and the hashes are in
`m1-replays-methane-rtx4090-2026-12-22.json`.

# Training against DeePMD-kit on its own examples (M1): missed by its rule, the training step the same for water, 2026-12-22

Unit 6 of the [plan](../../PLAN.md): DeePMD-kit's methane and water examples,
the same data, settings and steps, `dp --pt train` of 3.1.3 against omniMD's
trainer (06cf919), four seeds of each, float64. The bar was a validation error
of at most 1.1 times DeePMD-kit's for energy and force of all three cases.
The rule, written before any run, every seed's errors, the cause search and
the hashes are in `m1-parity-rtx4090-2026-12-22.json`; the harness is
[`bench/m1_parity.py`](../m1_parity.py).

| Case (training / validation frames, steps) | Error | omniMD | DeePMD-kit | Ratio [95% bounds] | By the rule |
| --- | --- | ---: | ---: | ---: | --- |
| `ch4` (161 / 40, 10,000) | energy | 0.616 | 0.691 | 0.891 [0.636, 1.249] | not decided |
|  | force | 0.0366 | 0.0398 | 0.918 [0.671, 1.257] | not decided |
| `nopbc` (1,650 / 412, 40,000) | energy | 180.2 | 173.2 | 1.040 [0.853, 1.270] | not decided |
|  | force | 0.6373 | 0.6501 | 0.980 [0.962, 0.999] | met |
| water (320 / 80, 40,000) | energy | 0.843 | 0.731 | 1.153 [0.967, 1.374] | **missed** |
|  | force | 0.0822 | 0.0793 | 1.037 [0.916, 1.174] | not decided |

The errors are geometric means over the seeds, energies in meV/atom, forces
in eV/Å. `ch4` is the molecule of the quick-start tutorial, `nopbc` the
combustion frames without a cell. **M1 is missed**: a ratio above 1.1 is a
miss whatever its bounds. Water ran 40,000 of the example's 100,000 steps and
`nopbc` 40,000 of its 4,000,000, with the decay of the learning rate shortened in
proportion, so the errors are not what the full examples reach. Where an
example leaves the batch size to DeePMD-kit it was fixed (7 for `ch4`, 4 for
`nopbc`). The rule in the record lists the departures that enter the training.

- **What the seeds can tell.** The bounds of water's energy include 1, so four
  seeds do not show that omniMD's error is larger, and they do not show parity
  either. The seeds of one program scatter by 5 to 22% in energy.
- **The rule was hard to pass**, seen only afterwards: with the scatter
  of these runs and two programs exactly alike it says "missed" in 39 to 52%
  of repeats and "met" in under 0.2%. That does not change the verdict.
- **No extension.** The rule allows more seeds for a case not decided;
  they could not have changed the verdict and were not run.

**The cause search**, in the order the rule gives:

1. Statistics and energy bias of the two programs agree to rounding in all
   three cases.
2. The learning curves of water show no sudden parting. omniMD's displayed
   validation force error is 0.96 times DeePMD-kit's in the first eighth of the
   run and 1.03 to 1.04 times in each later one, its validation energy error
   0.91 times in the first and 1.08 to 1.40 times in the later ones.
3. **For water the training step is the same.** omniMD started from the initial model of
   each of the four DeePMD-kit runs of water and took its frames in its order
   ([`bench/deepmd_replay.py`](../deepmd_replay.py)). After 40,000 steps the
   validation errors differ by at most 9.3e-8 of their value; the criterion,
   written before the replays, was 1%.
4. What is left is what the replays took from DeePMD-kit: the initial networks
   and the order of the frames. The initial networks of the two programs look
   alike in all 30 arrays of weights, biases and timesteps compared (smallest
   Kolmogorov-Smirnov p 0.068). DeePMD-kit
   visits a frame of water 116 to 134 times, omniMD 125 times each.

So water's ratio comes from the initial networks, the order of the frames, or
the chance of four seeds; these runs do not say which.

**Not shown.** The replays had periodic frames of one composition, one frame a
step, float64, and energy and force terms. Methane was not replayed here (it was
afterwards, [above](#replays-of-deepmd-kits-methane-runs-nopbc-the-same-one-seed-of-ch4-not-2026-12-22)), so
batches above one frame, frames without a cell (`nopbc`) and nets per pair of
types (`ch4`) rest on the comparison above, which decided only the force of
`nopbc`, and on the trainer's own tests. No speed was measured: the machine was shared.

The review of this record found two faults of the harness that these runs did not
meet, corrected since: a run of omniMD that diverges was reported as a failure
and left out, and `--share-card` took parts too short to have the run's learning
rate. The record names the copies that ran.

# Host checks for the kernels' 32-bit indices (#58), 2026-12-05

A search and a pass of the evaluator now fail with an error before three int
indices of the kernels could overflow: past `MAX_ATOMS` = 715,827,882 atoms;
when atoms plus cells plus one exceed `i32::MAX` (conservative: the cells plus
one alone must fit); and past `i32::MAX` entries of the frame sums' layout. No
kernel source changes. The rule, the suites' lines, the comparison and the
hashes are in `atom-bounds-rtx4090-2026-12-05.json`.
- **Suites:** 916 passes over the five suite runs t1 to t5 (release and debug,
  a GPU required; a test that runs in several counts each time), on the sources
  committed as 3ae06dd. The later commits change comments, the text of one
  error message and ROADMAP; on c5090d1, the last that changes a source file,
  the release GPU suite ran again (221 passed).
- **Outputs:** compared with the evaluator of f288a76 on 19 cases, 3 runs a
  build. The energies are the same to the bit in all of them, and so are the
  virials in the 13 cases where f288a76 repeats its own.
  - The rule's text asks for "within the base's own spread"; the script it
    names allows twice that. By the script no case fails.
  - The spread itself is exceeded by the virials in 3 of the other 6 cases, by
    a factor of at most 2.00 (w1536-f32t, 4.4e-16 against 2.2e-16 eV, exactly
    at the script's bar), and by the forces in 14 of the 19, by at most 1.50.
    Both builds run the same kernels, so that is what 3 runs scatter.
- **Not shown:** that every entry calls the checks (only the functions are
  tested), and no timing was made.

# initcheck reports nothing on the evaluator (#57), 2026-12-05

The se_e2_a descriptor kernels copied the environment rows of empty slots,
which nothing writes, and the results came back to the host with words that
nothing writes. No output depended on either. The descriptor now copies the
rows of neighbors only, and every word copied back is cleared first. The rule
with both amendments, every check's lines, the order of events and the hashes
are in `initcheck-fix-rtx4090-2026-12-05.json`.

| Check | Reading |
| --- | --- |
| compute-sanitizer initcheck, no kernel filter | 19 cases, 0 errors; the build before (fa728a8) reports errors in all 19 |
| Outputs against the build before, 3 runs a build | **12 cases**, not the 19: 0 failing |
| PTX | 6 of the 49 kernels of `gpu_model.rs`'s program differ, the six descriptor instantiations; the evaluator's other programs were not compared, their sources did not change |
| Suites t1 to t5, release and debug, a GPU required | 911 passes over the five runs |
| Evaluator's time, 12 cases, 5 alternated rounds | after/before 0.993 to 1.014, the build before against itself 0.998 to 1.012: no regression |
| Trainer's time, 3 alternated rounds | after/before 0.997 (float64), 1.003 (float32): no regression |

- **Outputs:** the energies are the same to the bit in all 12 cases, and so are
  the virials in the 7 where the build before repeats its own. The rest is held
  to twice the scatter of the build before, as amendment 1 sets it. The virials
  exceed that scatter itself in 1 of the other 5 cases (w12288-f64, 1.8e-15
  against 8.9e-16 eV, a factor of 2.00, exactly at the bar), the forces in 7 of
  the 12, by a factor of at most 1.33. The 7 cases added to initcheck later (se_e2_r,
  se_e3 and the hybrid with se_e3) were not compared here.
- **Order of events:** the rule was written before the source was edited or
  built, and amendment 1 before any timing. Amendment 2, the bar for the
  trainer, came after the evaluator's timing, 5 seconds into the trainer's
  and before any of its runs had ended; the 7 added initcheck cases had run
  by then. The times written inside `rule.txt` are 3 to 19 minutes ahead of
  the clock and must not be read as the order; the record gives the times of
  the files.
- **Looked at again with plain allocation, 2026-12-31 to 2027-01-01:** 158 cases
  with nothing reported, all controls seen, 1 se_e3 test open (it ran out of
  memory under the tool, with 0 errors up to there), in a run of
  compute-sanitizer initcheck at ff39ef0 with plain allocation instead of the
  driver's pool and no kernel filter, over the evaluator, the tests of the
  trainer and the device crate; 13 of the 158, with lists packed on the device,
  ran in a build with two added reads in the packing kernels; the tool does not
  see a word that an earlier pass wrote and a later one should have written
  again, shared memory, or a word that the host has set to zero, and the
  programs `omnimd-native-gpu-train` and `omnimd-native-gpu-test` themselves
  were not run under it.
- **The part of that se_e3 test that was missing, 2027-01-02:** the six periodic
  parts of `se_e3_trains_like_the_inference_path` had gone through, with 0
  errors, before the memory ran out. The seventh and last, a cluster without a
  cell, was then run as a test of its own, from a copy of its lines outside the
  repository, built against ff39ef0, under the same tool with plain allocation
  and no kernel filter: nothing reported, and three planted missing writes, in a
  shorter form of the part, were seen. The whole test has not run to its end
  under the tool.

# The neighbor search's input packed on the device (PR D2), kept; PR D's bars met, 2026-12-04

D2 is candidate (c) of PR D, with (d) riding in it. Everything is in
`device-pack-rtx4090-2026-12-04.json`: amendments 7 and 8 and the scripts
that stamped them, D2's notes, the threshold session's condition and
reading, the final build's checks (suites, planted errors, PTX, sanitizer),
the functional session's lines, the A/B's reading, the bars' reading and
the list of the sessions' files, each with its sha256. The raw session
records stay outside, named by their hashes.
- (c): when a search holds one periodic system named by no list, of at
  least T = 3,072 atoms, three kernels in their own module (`pack_place`,
  `pack_starts`, `pack_cells`) make the search's input on the device from
  the positions copied up once. Batches of two frames or more, open
  cells, named systems and smaller frames keep the host's pack. The neighbor list is the same to the
  last bit either way. `OMNIMD_DEVICE_PACK_ATOMS` overrides T when a
  potential is made; the bench takes `--device-pack ATOMS` and prints
  `searches` and `device_packs`.
- (d): the type map's keys are validated once (`ModelMetadata::type_keys`),
  frames map their names into a kept buffer (`Frame::type_ids_into`), and
  the sort's plain buffers are kept between evaluations.

**T was set first.** A session of one build (amendment 7 items 23 to 26)
timed the device's pack (`--device-pack 0`) against the host's
(`--device-pack 4000000000`) at 1,536 to 98,304 water atoms, 12 rounds on
the P-cores and 12 unmasked. Every candidate size passed in both, so T is
the least candidate, 3,072 atoms, written into the final build and named,
with that build's sha256 and the timed scripts' hashes, by amendment 8
before the A/B's first run.

**D2 is kept.** Its A/B against D1's build `run/prev-ec2f806` (sha256
58070bd5…), on D2's final build (sha256 c9a7ed9b…), read:

| Clause | Reading | Verdict |
| --- | --- | --- |
| 1: not slower than the base beyond max(spread, 1%) at 29 cases (27 on the P-cores, 2 unmasked) | none slower beyond its bound; the largest B/A - 1 is +0.36% (s-w1536, bound 1.20%) | holds |
| 2: faster beyond max(spread, 1%) at 12,288 and 98,304 atoms (float32, P-cores) | -6.30% and -6.54% against 1.00% | holds |
| 3: amendment 5 (results and check passes) | the functional session passed; 960 P-cores and 96 unmasked timed runs held | holds |

| Case (least of 12 rounds, P-cores) | Base | D2 | Saving | Projected |
| --- | ---: | ---: | ---: | ---: |
| water 98,304 atoms, float32 | 18,285.74 µs | 17,090.56 µs | 1,195.18 µs (6.54%) | 1,196.33 µs |
| water 12,288 atoms, float32 | 2,334.69 µs | 2,187.72 µs | 146.97 µs (6.30%) | 136.71 µs |
| water 6,144 atoms, float32 | 1,259.79 µs | 1,190.84 µs | 68.95 µs (5.47%) | — |
| water 3,072 atoms, float32 | 810.31 µs | 762.96 µs | 47.35 µs (5.84%) | — |
| water 98,304 atoms, float64 | 234,972.76 µs | 233,734.67 µs | 1,238.09 µs (0.53%) | — |

Unmasked, 12,288 atoms read -6.22% and 98,304 atoms -6.81%. Three cases
read above zero, each within its bound: w1536 +0.21% (1.91%), s-hybrid88
x1 +0.09% (1.60%) and s-w1536 +0.36% (1.20%). Float64 at 98,304 atoms
(-0.53%) lies within 1%: the device's work dominates there.

The saving is the host's (least on the P-cores, base / D2):
`issue.neighbors`, the packing and its upload, falls from 191.20 to 62.30
µs at 12,288 atoms and from 1,544.20 to 347.70 at 98,304; `host_prepare`
falls from 68.40 to 55.90 and from 659.40 to 573.50.

**PR D's bars are met.** Item 33's session ran once, on the P-cores, the
cumulative build (D1 and D2) against PR D's base `run/prev-af9ff5a`, 12
rounds, by the medians the rule names:

| Bar | Base (median) | D1 + D2 (median) | Saving | Verdict |
| --- | ---: | ---: | ---: | --- |
| 1: at least 0.8 ms less at 98,304 atoms | 18.7246 ms | 17.1603 ms | 1.5643 ms (8.35%) | met |
| 2: at least 4% less at 12,288 atoms | 2.3558 ms | 2.1981 ms | 0.1577 ms (6.69%) | met |

The A/B's figures are the least of 12 rounds and the bars' are medians, so
the two are not one measure, and D1's saving is not to be added to D2's.

**Looked into (rule 3).** Eight stage readings, in three stages, were
slower in D2 beyond max(rank spread, 2%). A read-only reading of the diff
(no timing; two readers, each challenged by a second, kept in the run
folder's `run/prd/d2/rule3-review/`) found:
- `issue.environment`, 1.6 to 2.8 µs more at 3,072 to 12,288 atoms. (The
  window after it, `issue.embedding`, which records only a mark for these
  frames, rises by 0.3 to 0.87 µs at the same sizes; it lies under the
  5 µs that rule 3 reads, so this comes from the records, not from rule
  3.) The source of those windows is the same in ec2f806 and 43b17d2, and
  all of D2's new work is issued before them; at 98,304 atoms in float32,
  which also packs on the device, `issue.environment` falls. Identical driver calls take longer while the device runs
  the queued pack; why is not known. The host stays far ahead of the
  device, so it cannot lengthen an evaluation.
- `issue.neighbors`, 0.5 to 1.3 µs more on frames of 88 to 224 atoms,
  which do not pack, and `device.neighbors` 0.45 µs more at hap0 (least
  19.46 to 19.91 µs). For these frames the search adds only a threshold
  lookup, three matches (one on the cell, two on the plan) and two counter
  increments on the host, with no copy, launch or allocation, and its
  kernel is unchanged; the cause is not known. `host_prepare` falls by about
  0.8 to 1.1 µs on the same frames, as (d) no longer validates the
  metadata or allocates the sort's vectors in every evaluation; the timed
  evaluations of those cases are within their bounds.
These decide nothing.

**Checks of the final build.** The suites in both profiles passed, and so
did the GPU suite with `OMNIMD_DEVICE_PACK_ATOMS=0`, under which every search
of one periodic system named by no list packs on the device unless its test
sets its own threshold; the planted
errors of item 17 were caught; only the three pack kernels are new in the
PTX; memcheck, initcheck and racecheck found nothing in D2's code, and the
racecheck control was caught. initcheck on the bench (12,288 water atoms,
float64) reports 1,032 errors in total (uninitialized reads in the base
kernel `se_e2_a_descriptor_f64` and one on a cudaMemcpy source, with
10,652,672 more skipped when the tool's error buffer overflowed), the same
on D1's build itself. It was a finding of the base, open when this was
written; #57 fixed it on 2026-12-05 (the entry above).

**What this does not show.**
- **One machine and one card:** an i9-14900K and an RTX 4090, the host held
  to its performance cores but for the unmasked sessions.
- **The MD loop was not timed:** the A/B times the bench's loops (single
  frames on its plain path and passes of `--bench-batches`), not the
  engine's MD loop.
- **Batches of two frames or more, open cells and named systems** keep the
  host's pack.
- **Times of different sessions are not one measure:** D1's build took
  18,285.74 µs at 98,304 atoms here and 19,697.18 µs in D1's session of
  2026-11-27, so the two PRs' figures are not to be chained.
- **Builds are not byte-reproducible here:** the same source rebuilt gives
  other bytes, so the records name the timed files by their sha256.

PR D is done: (a) and (c) with (d) shipped, and the pool of threads (b)
does not.

# Forces written into evaluations the caller keeps (PR D1), kept, 2026-11-27

D1 is candidate (a) of PR D (the section below): one frame by one model is
written into an evaluation the caller keeps. Everything is in
`eval-into-rtx4090-2026-11-27.json`: amendment 6 and the script that
stamped it, the conditions and readings of both nulls and of D1's
sessions, the dry runs' readings, D1's notes, and the build, suites, PTX
and functional records, each with its sha256. The raw session records
stay outside, named by their hashes.
- `Potential::eval_into` joins the contract with a default that replaces
  the kept evaluation; `Separate` and the engine's `Backend` forward it.
- `GpuPotential::evaluate_into` scatters the forces into the caller's
  buffer, which is resized only when the frame's atoms change.
- The MD loop of one system keeps a spare evaluation, writes into it and
  swaps it in at commit.
- The bench's plain path writes into a kept evaluation and ends with a
  check pass (amendment 5 item 4): every value written in place, within
  the bar of the run's first evaluation.

**D1 is kept.** Its A/B against the base build `run/prev-af9ff5a` (af9ff5a's
evaluator, sha256 7fe7cad0…), on D1's build (sha256 58070bd5…), read:

| Clause | Reading | Verdict |
| --- | --- | --- |
| 1: not slower than the base beyond max(spread, 1%) at 27 cases | largest ratio +1.35% (s-w192 x4, bound 6.66%); next +0.67% (s-hap224 x1, bound 1.73%) | holds |
| 2: faster beyond max(spread, 1%) at 98,304 atoms (float32, P-cores) | -1.14% against 1.00% | holds |
| 3: amendment 5 (results and check passes) | the functional session passed; 528 timed runs held, no problem | holds |

| Case (least of 12 rounds, P-cores) | Base | D1 | Saving | Projected |
| --- | ---: | ---: | ---: | ---: |
| water 98,304 atoms, float32 | 19,923.60 µs | 19,697.18 µs | 226.42 µs (1.14%) | 255.62 µs |
| water 12,288 atoms, float32 | 2,492.74 µs | 2,477.41 µs | 15.33 µs (0.61%) | 7.75 µs |
| water 98,304 atoms, float64 | 255,710.98 µs | 255,548.43 µs | 162.55 µs (0.06%) | — |

Only 98,304 atoms in float32 reads faster beyond its bound. 12,288 atoms
(-0.61%) and float64 (-0.06%) lie within 1%, and in float64 the base read
207 and 259 µs faster than itself in the two nulls. Unmasked, 98,304 atoms
read -1.66% and 12,288 atoms -0.29%.

The saving lies in the host's work after the results arrive
(`host_finish`, least on the P-cores): 834.5 to 620.4 µs at 98,304 atoms,
863.0 to 647.6 in float64 and 89.3 to 80.7 at 12,288. That is the fresh
force vector the base fills at every evaluation (its caller also drops the
old one, outside `host_finish`). Clause 2's margin is thin, 0.14% past its
bound (about 27 µs).

**How it was run.** The rule's "base, the change, base again, 5 rounds"
became, by amendment 6 (stamped 03:37):
- 12 rounds of the three builds (A the base, B D1, C the base again) in a
  Williams order, the rows ABC, BCA, CAB, CBA, ACB and BAC twice, with the
  row's first build run once before each case and set aside;
- every case of clause 1 on the P-cores (mask 0xfffc), then w12288 and
  w98304 in an unmasked session of 12 rounds;
- the card checked free before every round and every case, a busy check
  voiding its round (none was voided);
- K about a second of timed loop a run (400 at 12,288 atoms, 60 at
  98,304; float64 at 98,304 keeps PR C's K = 20, about 5 s), and the small
  set of #44 at four times its K.

The measure is the rule's least of each case. The rule names a spread but
does not define it; amendment 6 sets it to the 14th fastest of the case's
24 base runs over the least of A, less 1. B then reads slower beyond it
only if the 14 fastest of the case's 36 runs are all the base's: for a
build no different from the base a chance of 0.05% a case if the runs are
exchangeable, and at most 0.19% if they are exchangeable only within a
round (5.2% over the 27 cases). The chance is of a false slower only; at
98,304 atoms clause 2's bound is the larger of the 1% floor and the rank
spread (the floor in D1's session).

**The design was run on the base alone first.** Two null sessions ran the
same runner with the base's file as B:
- The first, at 6 rounds and with PR C's spread (|least C / least A - 1|),
  failed the condition written before it: hap0 read +1.37% against 1.00%,
  and four cases had |ratio| above 0.6%. Whole runs of one file differ by
  1.6% to 9.9% at the cases of 88 to 224 atoms (17 of the 20 lines by 2%
  to 6.5%), and a least of 6 hangs on one fast run; drawn again from its
  runs, that reading would trip clause 1 on the base alone in about 44% of
  sessions of 6 rounds. On that evidence, before the second null, the
  rounds became 12 and the spread the rank spread above.
- The second, at 12 rounds, passed its rank test: no case slower beyond
  its bound, and 98,304 atoms not faster beyond it (+0.24% against 1.15%).
  One batch line, s-ser88 x4, read faster beyond its bound (-1.43% against
  1.26%), which clause 2 does not read.

**Looked into (rule 3 of PR C).** Two issue stages read slower in D1 at
98,304 atoms, `issue.descriptor` and `issue.forces`, by about 2 µs (the
first 12.4 to 15.3 µs at its least unmasked, its median 12.6 to 14.5 on
the P-cores; the second alike). D1 does not change the code of those
stages, and the profile's wall time is 233 µs shorter (210 unmasked). The
cause is not known; it decides nothing.

**What this does not show.**
- **The sessions drifted.** In both 12-round P-cores sessions (the second
  null and D1's) the base's runs slowed by about 0.5% (the second null) to
  1% (D1's) from some 17 to 20 minutes in. Every round runs all three
  builds, so a drift widens the bounds rather than favouring a build; in
  the second null it lifted the bound at 98,304 atoms to 1.15%, within
  0.11% of the projection (in D1's session the bound there was the 1%
  floor). Its cause (heat, power state, or update tasks that ran then) is
  not established.
- **The MD loop was not timed:** the A/B times the bench's plain path,
  which writes into a kept evaluation as the MD loop of one system does;
  batches, committees and the barostat's trial evaluation keep their
  allocations.
- **One machine and one card:** an i9-14900K and an RTX 4090, the host held
  to its performance cores but for the unmasked session.
- **D1's saving is the host's**, so it shrinks as a share where the device
  work grows; in float64 at 98,304 atoms it is 0.06%.

Next is D2 of PR D, (c) with (d), against the build of D1's merge, by an
amendment of its own.

# The host's part of a large frame, measured part by part, and the first candidates chosen, 2026-11-26

PR C found that the host's part of a large frame is about 15% of an
evaluation: 0.371 of 2.613 ms at 12,288 water atoms and 3.1 of 20.25 ms at
98,304 (float32 tables, a08daf6). The card idles meanwhile. This section
reports the first steps of PR D, which targets that part. Its steps are 0
(the threads), 1 (the parts), 1b (a pool of threads) and 2 (four candidates
projected and the first ones chosen). **No code of the evaluation changed
with it.** Steps 1 and 1b timed probe builds of af9ff5a, whose patches stay
outside the repository. The base build alone was then run 20 times in each
of six cases for the spread of its results (a functional run, not a
timing). Everything is in `host-part-rtx4090-2026-11-26.json`: the rule and
its five amendments, step 0's outputs, the notes and tables of steps 1, 1b
and 2, step 1b's reading and the base's spread. Each file there carries its
sha256. The raw session records (1 to 6 MB each) stay outside, named by
their hashes.

**The rule.** A rule was stamped at 03:09, after step 0's runs and before
any timing of steps 1, 1b and 2. It fixed:
- four candidates, taken in order until their projections together reach
  both bars. Each one taken lands as a PR with its own A/B, except that one
  projecting under 1% at both sizes rides in the next PR taken:
  - (a) forces written into evaluations the caller keeps;
  - (d) serial work repeated in every evaluation (a closed list);
  - (b) the host's loops above a floor, on a parked pool of threads;
  - (c) the neighbor search's input packed on the device;
- the order: (a), (d), then the larger of (b) and (c) at 12,288 atoms;
- the bars: together the candidates must save at least 4% of the base's
  median evaluation at 12,288 atoms and 0.8 ms at 98,304.

Five amendments followed, each stamped before the session or reading it
governs:
1. how step 1's sessions run;
2. and 3. step 1b's sessions and readings;
4. the open terms of (c)'s projection, fixed before (c) was computed, but
   after (b)'s 116.68 µs was known and a rough estimate had put (c) near
   137 µs, as amendment 4 states;
5. clause 3 of the A/B, below.

The base build is `run/prev-af9ff5a` (sha256 7fe7cad0…), af9ff5a's
evaluator. Every session is held to the performance cores (mask 0xfffc)
except step 0's unmasked runs and step 1b's unmasked session, and the card
was checked free before every round that ran the evaluator.

**Step 0: threads on this host.**
- `std::thread::available_parallelism` answers 32 under a mask of 14
  processors: on Windows it ignores the process's affinity mask. So a pool
  sizes itself from `GetProcessAffinityMask`.
- Spawning per job is too slow:
  - `std::thread::scope` with 4 threads costs 97.7 µs a dispatch (median,
    no gap between dispatches);
  - a parked pool of 4 costs 0.5 µs;
  - after a gap of 1 ms the parked pool's dispatch costs 12.8 µs, still
    against 112.6 for the scope.
- So (b) needs a parked pool.

**Step 1: the parts** (mode A of the probe, profile phase). The first
session of 5 rounds failed the rule's check against the base at 12,288
atoms (issue.neighbors +5.05%, host_finish +5.31%) and at 98,304 in
float64 (host_finish +2.49%), so its split is not used. Amendment 1 set a
second session of 10 rounds in a Williams order, in which the probe passed
at both sizes: host_prepare, issue.neighbors and host_finish each within
max(spread, 2%) of the base. The table is the second session's.

| Part | 12,288: ms | Share | 98,304: ms | Share |
| --- | ---: | ---: | ---: | ---: |
| host_prepare | 0.0726 | 2.84% | 0.6393 | 3.16% |
| issue.neighbors (the packing and the upload), without the profile's clock calls | 0.1790 | 7.14% | 1.5146 | 7.49% |
| host_finish | 0.0937 | 3.72% | 0.8706 | 4.31% |
| the caller's drop of the last evaluation | 0.0003 | 0.01% | 0.0657 | 0.33% |
| the four together | 0.346 | 13.8% | 3.090 | 15.3% |

Each share is of the same run's mean evaluation in the probe's timed loop
(median 2.514 ms at 12,288 atoms and 20.193 at 98,304; the base's are 2.523
and 20.269).

Above the floor of 20 µs at 12,288 atoms, three loops remain: the packing's
`fill` (124.0 µs), the scatter of the forces (69.9 µs) and the mapping of
the species (27.7 µs). The sort (19.7 µs) and seven smaller loops stay
below the floor.

**Step 1b: the pool** (k threads; P-core and unmasked sessions of 200 runs
each, and a test of a cause of 40 runs).
- **c = 4:** in the unmasked session at 12,288 atoms, the one the rule
  reads for c, 4 threads are the only count within 5% of the least cost
  (94.3 µs, against 111.9 on 2 and 110.1 on 7; on the P-cores 91.3, 111.7
  and 204.1).
- **T = 3,072:** the least size from which the pool runs, in passes of at
  least T atoms. In the unmasked session, the one the rule reads for T, the
  three loops at k = 4 cost 1.065 of the serial time at 1,536 atoms, then
  0.838 at 3,072 and 0.296 at 98,304. On the P-cores alone 3,072 would not
  qualify (0.990 against the bar of 0.9).
- **(b) on the P-cores** saves 116.68 µs at 12,288 atoms (4.69% of the
  median evaluation of s1, the probe's serial setting, 2.490 ms) and
  1,258.78 at 98,304 (6.36% of 19.790 ms).
- **The mapping's serial check failed** at both sizes: the probe's serial
  mapping was faster than step 1's by more than the tolerance. A test of
  the cause, set before it ran, reproduced step 1's mapping with step 1's
  path (26.17 µs against 25.59 at 12,288 atoms), so the gap is a buffer
  kept between evaluations. The mapping's projection is used through that
  test only.

**Step 2: the projections and the choice** (µs; each share names its base).

| Candidate | 12,288 atoms | 98,304 atoms |
| --- | ---: | ---: |
| (a) forces into kept evaluations | 7.75 (0.31% of 2.523 ms) | 255.62 (1.26% of 20.269 ms) |
| (d) repeated serial work | 0 (every item below 5 µs) | 0 |
| (b) the loops on a parked pool, k = 4, T = 3,072 | 116.68 (4.69% of 2.490 ms) | 1,258.78 (6.36% of 19.790 ms) |
| (c) the packing on the device | 136.71 (5.42% of 2.523 ms) | 1,196.33 (5.90% of 20.269 ms) |

How the figures were made:
- (a): step 1's mode A host_finish and drop, less mode B's. Mode B writes
  the forces into a kept evaluation.
- (d): step 1's times for each item on the closed list.
- (b): step 1b's reading.
- (c): amendment 4's formula, plan + fill + the upload's excess bytes − the
  kernel's bytes at 900 GB/s. The grids are 8³ cells at 12,288 atoms and
  16³ at 98,304, 24 atoms a cell. Two agents computed (c) apart, a third
  tried to refute them, and a script recomputed every figure. On the rule's
  reading they agree within 4e-5 µs.

**The choice.**
- **The order is (a), (d), (c).** (c) projects more than (b) at 12,288
  atoms under every reading amendment 4 reports beside it: the excess taken
  as zero, a two-pass kernel, and both together. The least margin is +6.92
  µs.
- **After (c) both bars are reached:** 144.46 µs (5.73%) against 100.91,
  and 1,451.95 against 800. So **PR D stops before (b), and step 1b's pool
  does not ship in PR D.**
- **The PRs:**
  - D1 is (a) alone, since it projects more than 1% at 98,304 atoms;
  - D2 is (c), with (d) riding in it.
- The bars are judged once, on the build of D1 and D2 together against the
  base.
- Should a later rule take (b) after (c), what remains of it (the mapping
  and the scatter) projects 49.32 and 545.34 µs.

**The base against itself** (`base_spread`: 20 runs in each of six cases,
one process a run). The cases are 88 HAP atoms, and 12,288 and 98,304 water
atoms, each in float32 and float64.

| Case | Energies the same | Largest force difference | Largest virial difference |
| --- | ---: | ---: | ---: |
| 88 atoms, float32 | 19/19 | 9.75 ulp | 0 |
| 88 atoms, float64 | 19/19 | 7.00 ulp | 0 |
| 12,288 atoms, float32 | 19/19 | 8.00 ulp | 0.50 ulp |
| 12,288 atoms, float64 | 19/19 | 9.00 ulp | 1.00 ulp |
| 98,304 atoms, float32 | 19/19 | 8.00 ulp | 1.00 ulp |
| 98,304 atoms, float64 | 19/19 | 9.00 ulp | 1.00 ulp |

An ulp here is the unit in the last place of a double at the largest
absolute value of its kind, in both precisions. The force kernels add each
center's sum and its neighbors' forces with `atomicAdd` in no fixed order,
so one build's forces move in their last bits between runs. At 12,288 and
98,304 atoms each warp's sums also reach the block's total by `atomicAdd`,
so the virials move there too; at 88 atoms they do not. The energies,
summed in a fixed order, do not move. The rule's clause 3 asked for results
identical to the base's to the bit, which the base fails against itself.
Amendment 5 replaces it:
- energies to the bit;
- forces and virials within 64 ulp of the first base run;
- any value that is not finite fails.

With step 1's sessions counted too, the base against itself came to at most
11 ulp for forces and 2 for virials. (a)'s PR adds a check that every value
is written, since a bar on the results cannot see a value left from the
previous pass.

**What this does not show.**
- **These are projections from timed parts, not savings measured on the
  code that will ship.** Each PR's own A/B against the build before it (D1
  against `run/prev-af9ff5a`, D2 against D1's merge) judges what it saves;
  (d) is judged inside D2's.
- **(c)'s lead over (b) is thin on its narrowest reading** (6.92 µs). The
  formula counts neither the kernel's launches nor a grid too small to fill
  the card, which could come to several µs at 12,288 atoms.
- **The upload ran at 31.24 GB/s at 12,288 atoms and 21.11 at 98,304**, so
  the excess's time, scaled by bytes within a size, is approximate. With
  the excess at zero, (c) still ranks first.
- **PR C's figure for the same idea was 3.7% at 12,288 atoms and 1.46 ms at
  98,304.** It took the whole of `issue.neighbors` less 0.1 ms. This step
  counts what (c) removes (plan, fill and the excess) and gives 5.42% and
  1.196 ms.
- **(a)'s A/B has little room:** its projection passes 1% at 98,304 atoms
  (1.26%), and clause 2 needs a gain beyond max(spread, 1%) there. Step 1's
  mode B evaluation was 275.78 µs (1.36%) shorter than mode A's. If (a)
  misses clause 2, the rule drops it, and (c) with (d) still projects past
  both bars alone.
- **The probes' own cost** is about 4 to 5 µs a part at 12,288 atoms (mode
  A against mode 0, the same binary with the marks off). So no saving is
  taken as one session's time less another's.

# Where a large frame goes, and two follow-ups of the lanes not kept, 2026-11-23

The third step of the plan for large frames was to take whichever of two
savings promised more there: the products of the fitting nets at the
speed of the fastest kernel for each shape, or the input of the neighbor
search packed and uploaded by the device instead of the host. Both were
measured first, against rules written down before the runs, on the build
of #45 with water frames of 12,288 and 98,304 atoms. Neither promised 4%
at 12,288 atoms, so by the rule this change took the two smaller
follow-ups of #45 instead: the rows of the exact nets with 16 lanes a slot
in float32 too, in a force kernel of their own (the kernels of the tables
keep 8, which they must share), and the trainer's force kernel of the
rows likewise; and past every way the device keeps at once, the sums
across the warps for the narrow blocks of se_e2_a's tables while the pass
is just past (the miss at 968 centers of #45). Timed against #45 by rules
written before the timings, neither kept its place in the evaluation: the
16 lanes added 1.3% to an evaluation of 88 HAP atoms, and the sums 2.0% to
one of 1,120 blocks. The evaluation is that of #45 again; the trainer's
kernel keeps its 16 lanes by a rule of its own, with no gain measured.
The measurements are in the records
`large-frame-split-rtx4090-2026-11-22.json`,
`force-sums-past-rtx4090-2026-11-22.json` and
`force-exact-lanes-rtx4090-2026-11-23.json`, under the keys named in
parentheses; the timings held the host side to the performance cores
(the nsys traces did not), and the card was checked for other users
before every round of the evaluations
(the trainer's rounds, which came after them, were not checked one by
one). Two processes left by agents of an
earlier review (a `find` over the whole disk, a core each) were still
running at the end of #45's timings and were gone before the second run
of the sums and the timings of the change; whether they ran beside the
runs between is not known (`beside_the_timings`).

**Where a large frame goes** (`fitting_paths`, `kernels`). The fitting
nets by each path the evaluator offers, one build, three rounds
alternated, medians; fitting stage and evaluation in ms for the default,
the others against it:

| Case | Default | A net at a time | The fused kernel | cuBLAS every pass | Default again |
| --- | ---: | ---: | ---: | ---: | ---: |
| water 12,288, f32 tables | 0.847, 2.613 | +12.4%, +0.8% | +763%, +245% | −2.2%, −2.8% | −0.8%, −3.0% |
| water 98,304, f32 tables | 7.119, 20.25 | +12.6%, +3.4% | +678%, +237% | +1.5%, −0.1% | +1.6%, +1.4% |
| water 12,288, f64 tables | 22.16, 32.37 | −0.1%, +0.2% | −0.0%, +0.1% | +4.4%, +2.9% | +0.1%, +0.3% |
| water 98,304, f64 tables | 176.1, 256.7 | −0.0%, −0.0% | −0.1%, +0.0% | +6.0%, +4.0% | −0.0%, −0.0% |

No path beat the default beyond its control at both sizes, the first
rule's condition for a new threshold: in float32 cuBLAS for every pass is
the default's own path at these sizes (its −2.8% at 12,288 atoms lies
within the default's −3.0% against itself), and in float64 the default is
the fused kernel. Then the launches of one evaluation by nsys, the least
time of each kernel over four evaluations (two or three kernels of every
evaluation at 98,304 atoms took 0.35 to 0.6 ms longer than in the others,
and one kernel of two of the four at 12,288, apparently another context on
the card, which drives the display), float32 with tables, ms:

| Launches | 98,304 atoms | 12,288 atoms |
| --- | ---: | ---: |
| products of the fitting nets (grouped cuBLAS) | 5.28 | 0.72 |
| forces (se_e2_a_table_backward) | 3.60 | 0.48 |
| neighbor_search | 2.69 | 0.36 |
| descriptor | 2.16 | 0.28 |
| the fitting's other launches | 1.53 | 0.08 |
| environment | 0.78 | 0.10 |
| frame sums | 0.16 | 0.02 |
| all kernels | 16.21 | 2.03 |
| the card idle before the first kernel | 3.16 to 3.60 | 0.54 to 0.79 |

The grouped products are one CUTLASS kernel throughout; cuBLAS a net at a
time picks others by shape and was faster in five of the six products of
the larger chunk at 98,304 atoms: at the faster of the two for every
product, 4.44 ms instead of 5.28 there and 0.65 instead of 0.72 at 12,288
atoms (2.5% of the evaluation). The other launches of the fitting move 17
passes over rows × 240 entries, 1.53 ms against 1.78 for their bytes at
900 GB/s at 98,304 atoms, and stay in L2 at 12,288: nothing to save. The
card idles about 3.2 ms between the copy back of an evaluation and the
first kernel of the next. By the medians of the profiled runs
(`fitting_paths`, the host held to the performance cores) that is the
host's finish (0.90 ms) and preparation (0.66), and the packing of the
search input with its upload of 5.52 MB (1.56 together,
`issue.neighbors`; the upload took about 0.25 of it under nsys). The
second rule asked a saving of 0.8 ms at 98,304 atoms and 4% at 12,288: the
fitting offered 0.83 ms and 2.5%, the search input packed on the device
(an estimate of 0.1 ms left) 1.46 ms and 3.7%.
In float64 at 98,304 atoms the fused fitting kernel takes 174.1 ms of
249.0 (about 87% of the card's float64 rate by an estimate of 2.0 MFLOP
an atom), the stored tables 33.6, the forces 27.9, the descriptor 10.0 and
the search 2.46.

Seen on the way, for a later rule of its own: the search kernel itself,
13% and 14% of the evaluation at 98,304 and 12,288 atoms (2.69 of
20.25 ms and 0.36 of 2.61, the medians above), which writes about 36
bytes a slot (0.54 ms of its 2.69 at 900 GB/s), so that most of its time
is the scan and the ranking; the idle card at 98,304 atoms, 15% of an
evaluation under nsys (3.2 of 21.0 ms; 16% of the median); and, in the
run a net at a time, the force kernel of the two-net chunk at 3,457 µs
against 2,888 in the grouped run (the one-net chunk 714 against 717), the
same kernel, not explained. The 3,457 and 714 µs are from the trace of the
run a net at a time, which is not in the record but for the products of its
fitting nets (`kernels`), and the profiled runs do not show the difference:
a forces stage of 3.70 ms a net at a time against 3.81 by default at 98,304
atoms (`fitting_paths`).

**The sums just past every way** (`force-sums-past-rtx4090-2026-11-22.json`).
#45 found one miss among its ways: past what the device keeps at once in
every way, se_e2_a takes the narrow blocks without the sums, and at 968
centers those with the sums were 3.4% faster. One build, as it chooses
(def), with the sums forced past every way (sums) and as it chooses again
(def2), five rounds alternated, the least of each, µs:

| Case | Blocks | At once without the sums | def | sums | def2 | sums against def | Spread |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| HAP 88 ×11, f32 tables | 968 | 896 | 543.9 | 530.0 | 548.1 | −2.5% | 0.8% |
| HAP 169 ×6, f32 tables | 1,014 | 896 | 549.5 | 539.4 | 546.3 | −1.8% | 0.6% |
| HAP 88 ×12, f32 tables | 1,056 | 896 | 573.8 | 560.5 | 566.1 | −2.3% | 1.3% |
| HAP 224 ×5, f32 tables | 1,120 | 896 | 577.9 | 580.4 | 583.8 | +0.4% | 1.0% |
| HAP 169 ×8, f32 tables | 1,352 | 896 | 632.8 | 631.3 | 630.3 | −0.2% | 0.4% |
| HAP 88 ×16, f32 tables | 1,408 | 896 | 659.2 | 642.0 | 635.5 | −2.6% | 3.6% |
| water 1,536, f32 tables | 1,536 | 896 | 578.7 | 580.1 | 578.7 | +0.2% | 0.0% |
| HAP 224 ×8, f32 tables | 1,792 | 896 | 708.2 | 718.3 | 705.5 | +1.4% | 0.4% |
| HAP 88 ×24, f32 tables | 2,112 | 896 | 751.3 | 761.9 | 750.2 | +1.4% | 0.1% |
| water 12,288, f32 tables | 12,288 | 896 | 2,482.0 | 2,562.3 | 2,491.4 | +3.2% | 0.4% |
| water 98,304, f32 tables | 98,304 | 896 | 19,995.9 | 20,767.2 | 19,920.6 | +3.9% | 0.4% |
| HAP 88 ×11, f32 exact nets | 968 | 896 | 854.2 | 845.3 | 853.3 | −1.0% | 0.1% |
| HAP 88 ×16, f32 exact nets | 1,408 | 896 | 1,156.5 | 1,140.4 | 1,155.3 | −1.4% | 0.1% |
| water 1,536, f32 exact nets | 1,536 | 896 | 1,215.6 | 1,199.7 | 1,221.6 | −1.3% | 0.5% |
| water 12,288, f32 exact nets | 12,288 | 896 | 7,368.0 | 7,327.8 | 7,367.4 | −0.5% | 0.0% |
| HAP 88 ×9, f64 tables | 792 | 768 | 2,518.2 | 2,509.2 | 2,518.2 | −0.4% | 0.0% |
| HAP 224 ×4, f64 tables | 896 | 768 | 2,675.4 | 2,642.0 | 2,662.1 | −1.3% | 0.5% |
| HAP 88 ×12, f64 tables | 1,056 | 768 | 3,008.0 | 2,987.2 | 3,023.0 | −0.7% | 0.5% |
| HAP 88 ×16, f64 tables | 1,408 | 768 | 3,808.9 | 3,844.4 | 3,838.2 | +0.9% | 0.8% |
| HAP 224 ×8, f64 tables | 1,792 | 768 | 4,907.0 | 4,895.7 | 4,906.4 | −0.2% | 0.0% |
| water 1,536, f64 tables | 1,536 | 768 | 4,237.4 | 4,220.8 | 4,236.1 | −0.4% | 0.0% |
| water 12,288, f64 tables | 12,288 | 768 | 32,262.8 | 32,072.4 | 32,300.8 | −0.6% | 0.1% |
| water 98,304, f64 tables | 98,304 | 768 | 255,422.8 | 254,212.4 | 255,153.2 | −0.5% | 0.1% |

The rule written before the run allowed the sums everywhere past every
way only if no case got slower beyond its spread (or 1%); four did, in
float32 with tables from 1,792 blocks on. Its second clause allowed a
limit of blocks if size alone separated the faster cases from the slower
ones, the same in both precisions: in float32 with tables the faster end
at 1,056 blocks and the slower begin at 1,792, the cases between within
the bound, and nothing in float64 or with the exact nets is slower
beyond it. The limit, stated against what the device keeps so that it
carries to other cards, went into the change: the narrow blocks keep
their sums past every way while the pass has at most 1.25 times the
blocks the device keeps of them at once without the sums, so that their
second wave is at most a quarter full (1,120 blocks in float32 on the
RTX 4090, 960 in float64 with tables).

A review of the change found that this limit had been read off the cases
with tables alone, while the faster cases of the exact nets at 1,408 and
1,536 blocks lie past it. Those ran on the kernel of #45, which the change
then replaced for the exact nets, so they were measured again on the new
one (`exact_nets`). Before that run the rule was amended to give each
kernel its own limit, so that one case of the exact nets beyond its bound
could not take the sums from the kernels of the tables, whose code the
change kept; the kernel of the exact nets went by the three clauses over
its own cases, float64 included (`rule_exact_nets`). Least of five rounds,
µs:

| Case | Blocks | At once without the sums | def | sums | def2 | sums against def | Spread |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| HAP 88 ×11, f32 exact nets | 968 | 896 | 807.7 | 802.8 | 808.3 | −0.6% | 0.1% |
| HAP 88 ×13, f32 exact nets | 1,144 | 896 | 929.3 | 926.5 | 925.0 | −0.3% | 0.5% |
| HAP 88 ×16, f32 exact nets | 1,408 | 896 | 1,075.1 | 1,073.5 | 1,079.4 | −0.2% | 0.4% |
| HAP 88 ×18, f32 exact nets | 1,584 | 896 | 1,172.6 | 1,172.2 | 1,171.1 | 0.0% | 0.1% |
| HAP 88 ×20, f32 exact nets | 1,760 | 896 | 1,252.4 | 1,249.2 | 1,253.8 | −0.3% | 0.1% |
| HAP 88 ×24, f32 exact nets | 2,112 | 896 | 1,425.7 | 1,427.2 | 1,428.3 | +0.1% | 0.2% |
| water 1,536, f32 exact nets | 1,536 | 896 | 1,141.3 | 1,126.6 | 1,130.1 | −1.3% | 1.0% |
| water 12,288, f32 exact nets | 12,288 | 896 | 6,723.8 | 6,704.2 | 6,732.0 | −0.3% | 0.1% |
| HAP 88 ×9, f64 exact nets | 792 | 768 | 4,414.7 | 4,424.9 | 4,410.4 | +0.2% | 0.1% |
| HAP 88 ×11, f64 exact nets | 968 | 768 | 5,058.1 | 5,038.2 | 5,054.1 | −0.4% | 0.1% |
| HAP 88 ×13, f64 exact nets | 1,144 | 768 | 5,871.8 | 5,871.0 | 5,876.1 | 0.0% | 0.1% |
| HAP 88 ×16, f64 exact nets | 1,408 | 768 | 7,221.3 | 7,206.8 | 7,212.8 | −0.2% | 0.1% |
| HAP 88 ×20, f64 exact nets | 1,760 | 768 | 8,979.1 | 8,968.0 | 8,989.1 | −0.1% | 0.1% |
| water 1,536, f64 exact nets | 1,536 | 768 | 7,501.5 | 7,490.6 | 7,497.2 | −0.1% | 0.1% |

One case was faster beyond its bound, water at 1,536 atoms (1.3%; against
the second run without the sums 0.3%), none slower, and no case of HAP
faster. The first clause asks for a HAP case faster and the second for
cases slower, so neither gives the kernel of the exact nets the sums, and
past every way it took the narrow blocks without them, as before. The
script that applied the rule printed a limit of 1.75: with no case slower
it went on to the formula of a limit, which then has no upper end. The
decision quotes that line and says why it does not apply
(`decision_exact_nets`); the 968-center miss of #45 did not recur on the
kernel of 16 lanes (−0.6%). That kernel did not merge (below): the exact
nets take #45's kernel again, whose sums past every way were measured in
the first run alone, faster at 968, 1,408 and 1,536 blocks by 1.04%, 1.39%
and 1.31%, each beyond max(spread, 1%).

**The change against #45** (`force-exact-lanes-rtx4090-2026-11-23.json`).
The change as it then stood (its commit a71f562) against the build of
#45, which ran twice a round, five rounds alternated in one session, the
least evaluation of each, µs, and the least forces stage against #45's.
The rules, written before the timings: the 16 lanes stay if neither the
forces stage of float32 water with the exact nets at 1,536 and 12,288
atoms nor the evaluation of any float32 case with the exact nets is slower
than #45's beyond max(spread, 1%), the spread being #45 against itself
(rule 1); the sums stay if no case of their window is slower beyond it
(rule 2); any other case slower beyond max(spread, 2%) is looked into
before the change merges (rule 3). The cases of rule 1, float32 with the
exact nets:

| Case | Centers | #45 | The change | Against #45 | Spread | Forces stage |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| water 192 | 192 | 222.6 | 223.1 | +0.3% | 0.1% | +7.6% |
| water 1,536 | 1,536 | 1,127.3 | 1,122.0 | −0.5% | 0.2% | −2.3% |
| water 12,288 | 12,288 | 6,798.0 | 6,744.6 | −0.8% | 0.3% | −5.5% |
| HAP 88 | 88 | 152.3 | 154.4 | +1.3% | 0.1% | +10.8% |
| HAP 224 | 224 | 238.1 | 238.4 | +0.2% | 0.1% | +3.8% |
| HAP 88, committee of four | 352 | 439.8 | 435.4 | −1.0% | 0.1% | −8.2% |
| HAP 88 ×11 | 968 | 805.4 | 810.1 | +0.6% | 0.0% | +7.5% |
| HAP 88 ×16 | 1,408 | 1,077.3 | 1,076.7 | −0.1% | 0.1% | −1.4% |

The window of the sums, the kernels of the tables (the kernel of the exact
nets took none past every way, by the second run above):

| Case | Blocks | At once without the sums | #45 | The change | Against #45 | Spread | Forces stage |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| HAP 88 ×11, f32 tables | 968 | 896 | 502.8 | 494.6 | −1.6% | 0.3% | −9.2% |
| HAP 169 ×6, f32 tables | 1,014 | 896 | 504.9 | 499.8 | −1.0% | 0.4% | −7.6% |
| HAP 88 ×12, f32 tables | 1,056 | 896 | 512.0 | 514.8 | +0.5% | 0.5% | +0.9% |
| HAP 224 ×5, f32 tables | 1,120 | 896 | 527.8 | 538.3 | +2.0% | 0.0% | +10.9% |
| HAP 88 ×9, f64 tables | 792 | 768 | 2,343.4 | 2,347.0 | +0.2% | 0.1% | +1.2% |
| HAP 88 ×10, f64 tables | 880 | 768 | 2,449.4 | 2,420.4 | −1.2% | 0.0% | −8.2% |
| HAP 224 ×4, f64 tables | 896 | 768 | 2,484.4 | 2,462.9 | −0.9% | 0.0% | −6.4% |

The trainer, the best rate of three rounds of 3,000 steps on the
first-pass dataset of the HAP iteration 0, steps a second, #45 twice a
round:

| Model | #45 | The change | #45 again | Against #45 |
| --- | ---: | ---: | ---: | ---: |
| se_e2_a to 6 Å, float32 | 678.2 | 674.4 | 677.2 | −0.6% |
| se_e3 to 4 Å, float32 | 1,563.3 | 1,563.7 | 1,564.2 | +0.0% |
| se_e2_a to 6 Å, float64 | 308.0 | 308.3 | 308.1 | +0.1% |
| se_e3 to 4 Å, float64 | 443.8 | 443.9 | 443.4 | +0.0% |

With the 16 lanes the forces stage gained from 1,408 centers on and in the
committee, and lost in single passes of 88 to 968 centers; with the sums
it gained at 968 and 1,014 blocks and not at 1,056 and 1,120 in float32,
and in float64 at 880 and 896 but not at 792. One frame of 88 HAP atoms
took 1.3% longer with the exact nets in float32 (its forces stage 10.8%),
beyond the bound of 1%, and a batch of five frames of 224 atoms with
tables 2.0% longer at 1,120 blocks, where the first run of the sums had it
within its spread (+0.4%, spread 1.0%; here the spread was 0.03%). So, by
the rules, the evaluation's exact nets take 8 lanes in float32 again,
which makes their kernel that of the stored rows, and the evaluation
launches that one for them as #45 did; se_e2_a takes no sums past every
way, as before, and the limit goes with them rather than staying as a
limit of 0. The trainer's force kernel of the rows went by its own clause,
to stay unless its rate in float32 was lower beyond max(spread, 1%): it
was 0.6% lower, beyond the spread of 0.15%, so it stays by the rule, with
no gain measured. Nothing else was slower beyond its bound of rule 3: the
other 17 cases of the run (water with tables from 192 atoms in float32 and
1,536 in float64 to 98,304, the HAP frames alone and the committee with
tables, passes past the window, water with the exact nets in float64)
within −0.5% and +0.4% of #45, the 17 cases of the small set of #44 within
−1.7% and +1.9% (water 192 ×4 with tables, whose spread was 2.8%) and the
trainer's other rates within 0.1% (`decision`).

**What merged.** The evaluation's code is that of #45. Of the 76 kernels
the evaluation compiles, in its seven modules, 75 have the PTX of #45's
to the character, and the 76th is the trainer's force kernel of the rows
in float32 with 16 lanes, 72 registers and no spills as with 8
(`checks.ptx`); the trainer's own modules (18 kernels) were not compiled
for the comparison, and their source is that of #45. The workspace suite
passed in release, and the GPU suites of omnimd-mlmd and of omnimd-gpu
with omnimd-native in release and debug (`checks.suites`). No round of
mutants: what merged sets the number of lanes of one kernel, which the
trainer's tests hold to float64 whatever it is. After the review a float32
case of the trainer with an odd number of slots (41 and 80) was added, so
that a group of lanes in the last round of that kernel has no slot, as in
no float32 test since it took 16 lanes, and a comment of the kernels'
source says why it keeps them; every suite passed again, the evaluation's
76 kernels kept their PTX, and compute-sanitizer found nothing in the new
case (`checks_after_review`).

**compute-sanitizer** (`checks.compute_sanitizer`). memcheck and synccheck
of every kernel found nothing in five of the trainer's tests, the one of a
net of 20 outputs over the 16 lanes of a slot among them. racecheck of
every kernel in the two tests in float32 passed its budget of 45 minutes
and was stopped. racecheck of the changed kernel alone then showed
nothing, and so did a control: with the barrier between the sums of the
slots and their readers left out of `se_e2_a_backward_rows_f32`,
racecheck's default report (`--racecheck-report analysis`) gave 0 hazards
over the two tests with the kernel named in full, and over
`float32_networks_keep_steps_below_their_own_precision` alone with it
named by a substring, by `kne` or by a regular expression;
`--racecheck-report hazard` gave 39,920 errors over the two tests and
23,760 over that one. Every racecheck of this file before this one used
the default report, by the commands that ran them (`earlier_racechecks`):
those of the force kernels of #45, of the frame sums on the device and of
the lookups of the tables showed nothing, as the control did. With the
hazards reported, each run filtered to the kernels concerned (nsys showed
that each filter had launches to check in its tests), racecheck found
none: in the trainer's force kernels of the rows (se_e2_a and se_e2_r)
over all 26 of its tests, in the force kernels over the eight force tests
of `gpu_parity` that #45 took, in the kernels that look the tables up over
their test, in the frame sums over three of their tests, and in the
neighbor search over the eight tests of #37's run. The test of the copy
into page-locked memory launches no kernel. Only racecheck has a positive
control: nothing was planted for memcheck or synccheck.

**Not done.** The 16 lanes for the exact nets chosen by the size of the
pass: they took 2.3% and 5.5% off the forces stage at 1,536 and 12,288
water atoms and 8.2% off the committee's, and added 3.8% to 10.8% to it in
single passes of 88 to 968 centers; at the evaluation the gains came to 1%
at most. A narrower window of the sums: in float32 968 and 1,014 blocks
were 1.6% and 1.0% faster, in float64 880 and 896 were 1.2% and 0.9%
faster, and 1,056 and 1,120 were not. The sums past every way for the
exact nets on #45's kernel, which they take again: faster by 1.0% to 1.4%
at 968, 1,408 and 1,536 blocks in the first run, not measured since. Each
wants a rule and a run of its own.

# The force kernel of se_e2_a with a group of lanes a slot, 2026-11-22

The force kernel of se_e2_a is a block for each center: B to shared memory
with the pieces of the slots' tables, dB from the adjoint of the descriptor
(phase 1), five sums for every neighbor slot, dB contracted with the slot's
embedding row and its slope (phase 2), the float64 Jacobian of each slot
with the atomics of the neighbors' forces (phase 3), then the sums of the
block. Phase 2 gave each slot a warp, its 32 lanes over the 100 outputs of
the embedding, and added the five sums over the warp. A slot now has a
group of 8 lanes in float32 and of 16 in float64, so that a warp takes four
or two slots at once. The lanes of a group add their outputs in order and
then each other by halves, so the sums of a slot follow from the number of
lanes alone, and the kernel that looks the tables up and the one that reads
them stored still sum alike. The trainer's force kernel of se_e2_a is the
same code and changed with it. The section of 2026-11-20 on the sums of the
force kernels did not take the slots' step (10 to 14 µs of the kernel at
88 to 224 atoms) apart; this one does, on water frames. Its runs are in the
record `force-lanes-rtx4090-2026-11-22.json`, under the keys named in
parentheses; all held the host side to the performance cores, and the card
was checked for other users before every round of the evaluations and
once before the runs of the trainer. The two processes left by
agents of an earlier review (a `find` over the whole disk, a core each) ran
beside all of them, as beside the runs of the section after this one
(`beside_the_timings`). "With tables" is as an evaluation runs them by
default: looked up by the kernels in float32, stored in float64.

**Where the kernel's time went** (`phases_before`). Builds of the kernel
before (5490c4e) with probes: an environment variable has the evaluation
launch the force kernel of se_e2_a four more times, each launch returning
after a given step (the step travels in the high bits of an argument, so
the compiler keeps every step), and the forces stage grows by four times
the kernel up to that step. Water, float32, one model, three rounds
alternated, medians, µs:

| Kernel up to | 1,536 atoms, tables | 12,288 atoms, tables | 1,536 atoms, exact nets |
| --- | ---: | ---: | ---: |
| its launch, returning at once | 2.7 | 7.4 | 2.7 |
| B copied, the pieces of the slots found | 5.8 | 27.8 | 3.4 |
| dB (phase 1) | 12.8 | 139.2 | 10.8 |
| the sums of the slots (phase 2) | 92.3 | 659.6 | 153.7 |
| the Jacobians and the atomics (phase 3) | 96.5 | 683.2 | 175.4 |
| the sums of the block: all of it | 103.0 | 725.5 | 198.4 |
| Phase 2 alone | 79.5 | 520.4 | 142.9 |
| Phase 2, share of the kernel | 77% | 72% | 72% |

The measure is not exact: at 1,536 atoms with tables it puts the whole
kernel at 103.0 µs, more than the forces stage of 98.0 without the probe.
Under flags given only to the launches stopped after phase 2, phase 2 of
two more probe builds, each against itself without a flag (the probe
builds differ from each other by up to 16% in this phase), µs:

| Phase 2 | 1,536 atoms, tables | 12,288 atoms, tables | 1,536 atoms, exact nets |
| --- | ---: | ---: | ---: |
| second probe build, no flag | 80.1 | 527.5 | 143.1 |
| every slot of a block reads the row of slot 0 | 79.9 | 517.9 | 73.0 |
| third probe build, no flag | 70.3 | 454.7 | 142.0 |
| the six coefficients of an output read across the lanes | 73.1 | 456.0 | 144.0 |
| no sums over the warp | 44.5 | 317.7 | 140.6 |
| no fifth sum (the slopes of the quintics) | 70.9 | 449.8 | 141.3 |

With tables, reads that hit the cache after the first slot, a layout of
the coefficients read across the lanes and the fifth sum left out changed
nothing; leaving out the sums over the warp took 37% and 30% off the step.
On stored rows it was the reads: one row for every slot halved the step,
and the sums over the warp did not count. So the step waited: a warp had
one slot, and its lanes waited on the index of the slot, then its
environment row, then the piece of the table or the row of the embedding,
then five sums over 32 lanes, five steps each, one slot after the other.
Of the water frame of 1,536 atoms 60.7% of the slots are filled, 83.8 of
the 138 of sel [46, 92] a center; of the HAP frame of 88 atoms 35%, 74.2 of
the 212 of sel [44, 16, 60, 72, 20]: the neighbors within 6 Å, counted from
`cases/water-1536.jsonl` and `cases/hap/hap_bulk__H4Ca20O52P12.frame.jsonl`.

**The lanes of a slot** (`lanes_tried`). A prototype took the lanes of a
slot from the environment, alternated with the build before in three
rounds, forces stage, medians, µs:

| Case | Build before | 16 lanes | 8 lanes | 4 lanes |
| --- | ---: | ---: | ---: | ---: |
| water 1,536, f32 tables | 97.3 | 79.6 (−18.1%) | 71.8 (−26.3%) | 70.8 (−27.3%) |
| water 12,288, f32 tables | 756.0 | 550.9 (−27.1%) | 478.0 (−36.8%) | 465.3 (−38.5%) |
| water 1,536, f32 exact nets | 209.1 | 208.8 (−0.1%) | 214.5 (+2.6%) | 272.5 (+30.3%) |
| HAP 88, f32 tables | 20.5 | 18.2 (−11.4%) | 17.4 (−15.4%) | 17.6 (−14.1%) |
| HAP 88, committee of four, f32 tables | 41.4 | 38.6 (−6.7%) | 35.0 (−15.3%) | 35.8 (−13.4%) |

With tables 4 lanes were the fastest at 1,536 and 12,288 atoms and 8 nearly
so, and 8 the fastest on the HAP frames; on stored rows 4 lost 30%, where 16
kept the time of the build before and 8 gave up 2.6%. The tables looked up
and stored must sum alike, so the two share the lanes: 8 in float32.

Then a vote of the warp before the sums of a round, so that a round
without a live slot in the warp skips them (the slots of a type are filled
from its first, so the empty ones come in runs), and the lanes in float64:
the groups without the vote, with it (8 lanes in float32, 16 in float64),
and with the vote and 8 or 16 lanes in both precisions, alternated with the
build before twice in three rounds; the rules of the choice were written
down before the run (`decision_rules`). Forces stage, medians, µs:

| Case | Build before | Groups | With the vote | Vote, 8 lanes | Vote, 16 lanes | Before, again |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| HAP 88, f64 tables | 63.0 | 45.9 (−27.0%) | 37.6 (−40.2%) | 34.0 (−45.9%) | 37.3 (−40.7%) | 62.9 (−0.1%) |
| HAP 88, committee of four, f64 tables | 195.7 | 152.6 (−22.0%) | 123.3 (−37.0%) | 141.5 (−27.7%) | 122.3 (−37.5%) | 198.2 (+1.3%) |
| HAP 169, f64 tables | 114.5 | 84.0 (−26.7%) | 65.9 (−42.4%) | 61.1 (−46.7%) | 65.8 (−42.6%) | 114.5 (+0.0%) |
| HAP 224, f64 tables | 117.9 | 84.2 (−28.6%) | 67.0 (−43.1%) | 62.4 (−47.1%) | 67.0 (−43.2%) | 117.9 (−0.0%) |
| water 1,536, f64 tables | 738.8 | 477.8 (−35.3%) | 501.5 (−32.1%) | 660.0 (−10.7%) | 501.2 (−32.2%) | 740.6 (+0.2%) |
| water 12,288, f64 tables | 5,820.1 | 3,611.7 (−37.9%) | 3,266.9 (−43.9%) | 4,345.5 (−25.3%) | 3,254.2 (−44.1%) | 5,805.3 (−0.3%) |
| HAP 88, f32 tables | 20.4 | 17.6 (−14.1%) | 17.3 (−15.5%) | 17.5 (−14.5%) | 18.0 (−12.1%) | 20.5 (+0.5%) |
| HAP 88, committee of four, f32 tables | 41.1 | 34.8 (−15.4%) | 34.6 (−16.0%) | 34.5 (−16.1%) | 37.1 (−9.8%) | 41.2 (+0.0%) |
| water 1,536, f32 tables | 97.4 | 71.6 (−26.5%) | 73.3 (−24.7%) | 72.8 (−25.3%) | 74.9 (−23.1%) | 97.3 (−0.1%) |
| water 1,536, f32 exact nets | 209.1 | 214.9 (+2.8%) | 215.1 (+2.9%) | 215.0 (+2.8%) | 208.8 (−0.2%) | 209.4 (+0.1%) |

(The vote with 8 lanes is the kernel of the vote in float32, with 16 in
float64; each pair came out within 1.2% of itself.) The vote took a further
13 to 16 points off the forces stage of the HAP frames in float64 and 6 off
water at 12,288 atoms, but added 5.0% to it for water at 1,536 atoms in
float64 and 2.4% in float32, more than the build before differed from
itself: by the first rule it stays out. With the vote, 8 lanes in float64
were 7% to 10% faster than 16 on one HAP model alone, 15% slower on the
committee of four and 32% to 33% slower on water: 16 stay. The entry "Two or
four neighbor slots of a warp at a time" under "What gave nothing" of
2026-11-19, worse in float64 at 88 and 224 atoms, was a probe of a kernel
whose first lane still turned the sums of a slot into double and whose
every warp reduced its own sums of the block, both since changed; how its
lanes were split is not recorded. With the kernel of now, 16 lanes in
float64 take 22% to 29% off the forces stage of the HAP frames of 88 to
224 atoms.

**The kernel against the build before** (`force_kernel`): 5490c4e, this
change and 5490c4e again, alternated in five rounds, every case in every
round; medians, µs:

| Case | Forces stage before | After | Change | Control | Evaluation before | After | Change | Control |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| water 192, f32 tables | 24.4 | 19.5 | −20.1% | +0.3% | 187.6 | 177.5 | −5.4% | −2.7% |
| water 1,536, f32 tables | 97.4 | 71.9 | −26.2% | −0.0% | 606.6 | 578.4 | −4.7% | −0.1% |
| water 12,288, f32 tables | 751.5 | 489.6 | −34.8% | +0.3% | 2,770.4 | 2,501.9 | −9.7% | +0.2% |
| water 98,304, f32 tables | 5,927.7 | 3,819.6 | −35.6% | −0.4% | 22,199.2 | 20,000.5 | −9.9% | −0.3% |
| water 1,536, f64 tables | 740.4 | 474.8 | −35.9% | −0.5% | 4,524.1 | 4,255.4 | −5.9% | +0.0% |
| water 12,288, f64 tables | 5,782.2 | 3,611.8 | −37.5% | +0.1% | 34,553.7 | 32,359.4 | −6.4% | +0.0% |
| water 98,304, f64 tables | 46,127.9 | 28,591.7 | −38.0% | +0.1% | 274,116.8 | 256,603.4 | −6.4% | +0.1% |
| water 1,536, f32 exact nets | 208.9 | 214.5 | +2.7% | −0.0% | 1,220.1 | 1,221.0 | +0.1% | +0.1% |
| water 12,288, f32 exact nets | 1,313.7 | 1,384.4 | +5.4% | +0.6% | 7,396.4 | 7,417.2 | +0.3% | −0.2% |
| HAP 88, f32 tables | 20.6 | 17.3 | −16.1% | −1.2% | 139.6 | 135.0 | −3.3% | −0.2% |
| HAP 88, committee of four, f32 tables | 42.1 | 35.9 | −14.6% | −0.0% | 300.5 | 293.4 | −2.4% | −0.3% |
| HAP 169, f32 tables | 26.3 | 22.7 | −13.8% | −0.2% | 174.3 | 169.8 | −2.5% | −0.4% |
| HAP 169, three models, f32 tables | 56.3 | 46.4 | −17.5% | +0.2% | 358.9 | 348.9 | −2.8% | −0.4% |
| HAP 224, f32 tables | 27.4 | 23.2 | −15.2% | +0.1% | 191.2 | 187.4 | −2.0% | +0.5% |
| HAP 88, f64 tables | 62.8 | 46.2 | −26.5% | +0.4% | 400.1 | 383.4 | −4.2% | −0.2% |
| HAP 88, committee of four, f64 tables | 196.2 | 149.3 | −23.9% | +0.8% | 1,091.2 | 1,043.4 | −4.4% | −0.0% |
| HAP 169, f64 tables | 114.8 | 84.2 | −26.7% | +0.1% | 707.9 | 672.9 | −4.9% | −0.2% |
| HAP 224, f64 tables | 118.1 | 84.3 | −28.6% | +0.0% | 741.7 | 704.0 | −5.1% | +0.2% |

The forces stage took 20% to 36% less in float32 with tables, from 192 to
98,304 water atoms, and 36% to 38% less in float64; 14% to 18% less for
the HAP frames in float32 and 24% to 29% in float64. An evaluation of
12,288 water atoms in float32 with tables took 2.50 ms against 2.77, one of
98,304 atoms 20.0 ms against 22.2; in float64 32.4 against 34.6 ms and 257
against 274. The HAP evaluations were 2.0% to 3.3% shorter in float32 and
4.2% to 5.1% in float64. With the exact nets in float32 the stage took 2.7%
and 5.4% more, the evaluation 0.1% and 0.3%. The medians of the evaluation
of 192 atoms moved with the control (−2.7%); the least of each,
181.6 → 176.3 µs (−2.9%) with the control at +0.1%, and the least of the
other cases came within 1.1 points of their medians' changes. The device
keeps as many force blocks at once as before in every case.

**The ways of the force blocks** (`ways`): the cases of the section "The
force kernels take the blocks the device keeps at once", the build before
twice a round and this change as it chooses and with each of its four ways
forced, five rounds, the least of each. In 60 of the 64 cases the way it
chose came within 1.5% of the fastest forced way. Of the other four, three
ran the way that was fastest when forced (they are 1.6% to 1.9% from a
second run of that way), and one is a miss: se_e2_a in float32 with tables
on eleven frames of 88 atoms, 968 centers, past what the device keeps at
once in every way, took the narrow blocks without the sums (553.2 µs)
where those with the sums took 534.5, 3.4% less. Against the build before,
the evaluations with se_e2_a were 0.7% to 6.7% shorter but at 968 centers
(+0.1%) and for water with the exact nets on three frames (+0.3%); with
se_e2_r, whose kernel did not change, −0.6% to +1.2%, the build before
against itself −2.0% to +1.8%. The build timed here was this change before
its comments and tests were final; it computes the same as the commit
(`same_results`: energies and virials the same bits, forces within the
9e-15 eV/Å by which two runs of one build differ).

**The small set** (`small`): the build before, this change and the build
before again, alternated in three rounds, the least of each, µs:

| Case | Centers | Before | After | Before, again | Change | Control |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| HAP se_e2_a f32 tables, 88 ×1 | 88 | 138.7 | 135.4 | 141.4 | −2.3% | +1.9% |
| HAP se_e2_a f32 tables, 88 ×4 | 352 | 254.6 | 247.2 | 255.4 | −2.9% | +0.3% |
| HAP se_e2_a f32 tables, 88 ×12 | 1,056 | 574.1 | 557.0 | 563.8 | −3.0% | −1.8% |
| HAP se_e2_a f32 tables, 169 ×1 | 169 | 173.2 | 168.3 | 172.0 | −2.8% | −0.7% |
| HAP se_e2_a f32 tables, 169 ×3 | 507 | 331.7 | 320.7 | 329.5 | −3.3% | −0.7% |
| HAP se_e2_a f32 tables, 224 ×1 | 224 | 190.7 | 186.8 | 190.6 | −2.1% | −0.0% |
| HAP se_e2_a f32 tables, 224 ×4 | 896 | 513.8 | 508.1 | 512.8 | −1.1% | −0.2% |
| HAP se_e2_a f64 tables, 88 ×1 | 88 | 397.4 | 383.9 | 396.2 | −3.4% | −0.3% |
| HAP se_e2_a f64 tables, 88 ×4 | 352 | 1,071.2 | 1,034.2 | 1,079.8 | −3.5% | +0.8% |
| HAP se_e2_r f32 tables, 88 ×1 | 88 | 109.0 | 107.9 | 110.0 | −1.0% | +1.0% |
| HAP se_e2_r f32 tables, 88 ×4 | 352 | 180.1 | 180.0 | 178.5 | −0.0% | −0.8% |
| HAP se_e2_a with se_e3 f32 tables, 88 ×1 | 88 | 203.8 | 200.3 | 206.8 | −1.7% | +1.5% |
| HAP committee of four f32 tables, 88 ×1 | 352 | 300.7 | 291.3 | 299.5 | −3.1% | −0.4% |
| HAP committee of four f32 tables, 224 ×1 | 896 | 498.7 | 490.1 | 493.6 | −1.7% | −1.0% |
| water se_e2_a f32 tables, 192 ×1 | 192 | 181.7 | 177.4 | 181.7 | −2.3% | +0.0% |
| water se_e2_a f32 tables, 192 ×4 | 768 | 449.3 | 455.2 | 455.9 | +1.3% | +1.5% |
| water se_e2_a f32 tables, 1,536 ×1 | 1,536 | 605.2 | 579.2 | 601.0 | −4.3% | −0.7% |

Every pass with se_e2_a was 1.1% to 4.3% shorter but for four water frames
of 192 atoms, 1.3% longer with the control 1.5% longer; se_e2_r, whose
kernel did not change, −1.0% and −0.0%.

**The trainer** (`trainer_f32`, `trainer_f64`): 3,000 steps on the frames of
the HAP iteration 0, the build before twice a round, three rounds, the best
rate of each, steps a second:

| Model | Precision | Before | After | Before, again | Change | Control |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| se_e2_a to 6 Å, the pipeline's | float32 | 623.1 | 627.1 | 622.5 | +0.6% | −0.1% |
| se_e3 to 4 Å | float32 | 1,469.4 | 1,476.5 | 1,481.9 | +0.5% | +0.9% |
| se_e2_a to 6 Å, the pipeline's | float64 | 283.9 | 286.3 | 283.4 | +0.8% | −0.2% |
| se_e3 to 4 Å | float64 | 412.3 | 412.1 | 411.6 | −0.0% | −0.2% |

A step of se_e2_a is 0.6% and 0.8% faster, se_e3 (no se_e2_a kernel)
within its control; the final force error of every run is the build
before's to the digits printed.

**Agreement** (`tables_and_stored_agree`, `same_results`). On the 83
sealed-test HAP frames with two trained se_e2_a models (one trained by
omniMD, one by DeePMD-kit), tables from 0.5 Å: the energies are the same
bits as the build before's in both precisions; float32 forces moved by at
most 1.5e-6 eV/Å (the largest force is 6.1) and virials by 1.0e-5 eV, the
new order of a slot's sums, against 8.1e-6 eV/Å between the tables and the
exact nets; float64 forces by at most 1.0e-14 eV/Å and virials by 8.5e-14
eV. The kernels that look the tables up and those that read them stored
give the same energies and virials to the bit and forces within 1.3e-14
eV/Å in both precisions (the forces of the neighbors are added with
atomics in no fixed order: two runs of one build differ by up to 9e-15).

**Checks.** The workspace's tests in release (240), those of the GPU crates
in release and debug (208 each) and those of the engine with the device,
in release and debug as well (93 each), pass, and rustfmt finds nothing.
The output of these runs was not kept; the nearest run on record, with the
same counts and rustfmt clean, is that of edbe6a0 in #46, whose evaluation
code is that of a08daf6 (`force-exact-lanes-rtx4090-2026-11-23.json`,
`checks.suites`).
The float32 passes of the tables test (nets of 40, 136, 100 and now 20
outputs) are held to the CPU as well, which shares none of the kernels'
sums, and the float32 trainer follows
float64 with an se_e2_a net of 20 outputs, which the lanes of a group share
unequally (3 or 2 a lane in float32, 2 or 1 in float64). Fourteen mutants
of phase 2 (which slots a group takes, which are live, the outputs of a
lane, the sums over the group, the write), each run against `gpu_parity`
and `gpu_train`: twelve fail them, and the two that pass are equivalent:
the write of a group past the last slot, whose zeros land in the room of
the block's sums, which phase 0 cleared and nothing has written yet, and
an empty slot taken as live, whose sums land where phase 3 never reads.
compute-sanitizer's memcheck, racecheck and synccheck found nothing on the
force tests of `gpu_parity` and the trainer's (racecheck in its default
report, which showed nothing for a race planted in a force kernel either:
see 2026-11-23). A review by eight agents found no defect in the kernel;
what it found in the comments, the docs and the tests was mended before
the commit.

**What this costs.** In float32 the stored rows, those of the exact nets
and the tables when they are not looked up, take 8 lanes too, where 16
kept their time: the forces stage 2.7% and 5.4% longer at 1,536 and 12,288
water atoms, the evaluation 0.1% and 0.3%. A lane now takes 12 or 13
outputs of a slot where it took 3 or 4, and these kernels wait on their
reads.

**Not done.** The exact nets in float32 could take 16 lanes in a kernel of
their own, since nothing else must sum like them. The vote, or a loop over
the filled slots alone (with their counts by type in shared memory), which
would leave out the empty slots and the rounds without one, without the 5%
it cost at 1,536 water atoms. The same groups for se_e2_r's force kernel,
which has a warp a slot still, and for the kernel of se_e3 that takes
dE/dθ from stored rows, a warp a row. dB took
111 µs of the kernel at 12,288 water atoms, 16 times its 7 at 1,536 for 8
times the atoms. Past what the device keeps at once in every way (968
centers), the narrow blocks with the sums took 3.4% less than those
without.

# The host's sums in the kernel's order, faster, 2026-11-22

Below the threshold of the section after this one the host forms the sums
of every frame from the whole buffer of results, in the order of the
kernel and so to the same bits as the device. That section found what the
order cost: on the committee of four HAP models on the frame of 88 atoms
(352 centers) the host's work after the copy back took 12.3 µs, against 9.0
for the plain sums of a build on the way (a1), which gave a1's gain there
back. `frame_sums_on_host` now makes the same additions with less work: the
ten sums of each thread go into its lane as one row, not one value at a
time across the lanes; the lanes are cleared only as far as the threads
reach them; and the steps within the warp leave out the lanes that hold
zeros (a sum that begins at zero is never the negative zero, so a lane of
zeros added to it leaves its bits as they are). The runs of this section
are in the record `host-sums-rtx4090-2026-11-22.json`, under the keys named
in parentheses. Two processes left by agents of an earlier review (a `find`
over the whole disk, a core each) ran beside all of them, as beside the
later runs of the section after this one; they could not be stopped from
the session (`beside_the_timings`).

**The host's work after the copy back** (`host_finish_small`): the
committee of four and one model on the frame of 88 atoms, float32 with
tables, the builds alternated, five rounds; medians of the profile's marks
and the least time of an evaluation, µs (this change with the threshold
still at 384, which both passes are below either way):

| Build | Committee of four, 88: after the copy back | Its evaluation | One model, 88: after the copy back | Its evaluation |
| --- | ---: | ---: | ---: | ---: |
| the build before the host path | 9.09 | 302.0 | 5.18 | 142.0 |
| a1 | 8.60 | 301.0 | 5.49 | 138.3 |
| the host path (ba1f057) | 12.65 | 303.6 | 6.45 | 139.0 |
| this change | 9.48 | 299.3 | 5.35 | 137.8 |

The committee's work after the copy back fell from 12.65 to 9.48 µs, 0.9
above a1's, and its evaluation from 303.6 to 299.3 µs, the least of the
four builds; that of one model from 6.45 to 5.35 µs, below a1's 5.49.

**Where the device's sums pay, measured again** (`crossover`,
`crossover_again`): with the host's sums cheaper, one build with the sums on
the device (`--device-sums 0`), on the host (`--device-sums 1000000000`)
and on the device again as control, alternated, in two runs of seven
rounds, the least of each; HAP models but where water is named, all with
tables; "host / device" is positive where the device's sums were faster:

| Case | Centers | Host / device | Again / device | Host / device, again | Again / device, again |
| --- | ---: | ---: | ---: | ---: | ---: |
| se_e2_a f32, 88 ×1 | 88 | −8.32% | −1.48% | −5.07% | +0.46% |
| se_e2_a f32, 88 ×2 | 176 | −3.02% | −0.22% | −2.18% | +0.07% |
| se_e2_a f32, 88 ×3 | 264 | −1.78% | +0.40% | −0.56% | +0.04% |
| se_e2_a f32, 88 ×4 | 352 | −0.96% | −0.41% | −0.52% | −0.21% |
| se_e2_a f32, 88 ×5 | 440 | −0.42% | +0.47% | +0.39% | +0.37% |
| se_e2_a f32, 88 ×6 | 528 | −0.96% | −1.11% | +0.29% | −0.01% |
| se_e2_a f32, 88 ×8 | 704 | −0.07% | −0.40% | +0.98% | +0.47% |
| se_e2_a f32, 88 ×12 | 1,056 | +4.51% | +0.88% | +3.56% | +0.43% |
| se_e2_a f64, 88 ×1 | 88 | −2.10% | −0.08% | −1.78% | +0.02% |
| se_e2_a f64, 88 ×2 | 176 | −0.83% | +0.18% | −0.45% | +0.23% |
| se_e2_a f64, 88 ×3 | 264 | −0.87% | −0.12% | +0.00% | +0.07% |
| se_e2_a f64, 88 ×4 | 352 | −0.59% | +0.48% | −0.04% | +0.27% |
| se_e2_a f64, 88 ×6 | 528 | −0.47% | −0.27% | +0.08% | −0.01% |
| se_e2_a f64, 88 ×8 | 704 | −0.03% | −0.11% | +0.09% | +0.20% |
| se_e2_a f32, 224 ×1 | 224 | −1.80% | +0.52% | −2.02% | −0.42% |
| se_e2_a f32, 224 ×2 | 448 | −0.79% | −0.67% | −0.72% | −0.72% |
| se_e2_a f32, 224 ×3 | 672 | +0.33% | −0.16% | +0.96% | −0.20% |
| se_e2_a f32, 224 ×4 | 896 | +1.16% | +1.09% | +0.70% | −0.66% |
| se_e2_r f32, 88 ×1 | 88 | −5.76% | −0.51% | −6.48% | −0.15% |
| se_e2_r f32, 88 ×2 | 176 | −2.11% | −0.08% | −2.85% | +0.36% |
| se_e2_r f32, 88 ×4 | 352 | −0.71% | +0.91% | −1.10% | +0.66% |
| se_e2_r f32, 88 ×8 | 704 | +1.16% | +0.85% | +1.10% | −0.20% |
| se_e2_a with se_e3 f32, 88 ×1 | 88 | −4.59% | −0.05% | −6.94% | −0.62% |
| se_e2_a with se_e3 f32, 88 ×2 | 176 | −1.23% | +0.92% | −1.96% | +0.46% |
| se_e2_a with se_e3 f32, 88 ×4 | 352 | +0.44% | +0.08% | −0.28% | +0.40% |
| se_e2_a with se_e3 f32, 88 ×8 | 704 | +1.24% | +0.33% | +1.07% | −0.02% |
| committee of two f32, 88 ×1 | 176 | −0.44% | +0.15% | −2.27% | −0.34% |
| committee of two f32, 88 ×2 | 352 | −0.85% | −0.02% | −1.07% | −0.23% |
| committee of two f32, 88 ×4 | 704 | +0.37% | +0.35% | +0.99% | −0.10% |
| committee of four f32, 88 ×1 | 352 | −1.86% | −0.95% | +0.88% | +0.63% |
| committee of four f32, 88 ×2 | 704 | −0.54% | −0.48% | +0.55% | +0.11% |
| committee of four f32, 169 ×1 | 676 | −0.69% | −0.09% | −0.08% | +0.21% |
| water se_e2_a f32, 192 ×1 | 192 | −2.20% | −0.47% | −1.97% | +0.19% |
| water se_e2_a f32, 192 ×2 | 384 | −0.47% | +0.23% | +0.32% | +0.46% |
| water se_e2_a f32, 192 ×3 | 576 | +0.91% | +0.31% | +0.80% | −0.17% |
| water se_e2_a f32, 192 ×4 | 768 | +1.51% | −0.52% | +0.81% | −0.14% |

The controls stayed within −1.5 to +1.1% and −0.7 to +0.7%. Up to 352
centers the host's sums were faster in both runs but in three cases, where
the two were within 1.9% (the float64 frames at 264, the hybrid with se_e3
and the committee of four at 352); from 384 to 528 the two were within 1%,
the host's faster in both at 448; at 576 the device's sums were faster in
both runs (by 0.9 and 0.8%), the fewest centers at which they were, and
beyond that faster in both or within 1%, by up to 4.5% at 1,056, but for
the committee of four on 169 atoms (676), where the host's were faster in
both runs, by 0.7 and 0.1%. By the rule that set 384, the threshold
(`DEVICE_SUMS_CENTERS`) is now 576. A first run of five rounds
(`crossover_beside_a_merge`), made while the change before was merged
(pushes, fetches, a copy and a hash of the evaluator), had a control that
moved by −3.1 to +2.9% and was not used.

**Against the host path**: this change with its threshold of 576 against
the build of the host path (ba1f057), that build again as control,
alternated. On the cases of the table above (five rounds,
`against_the_host_path_around_the_threshold`) the passes below 384
centers, whose sums the host forms in both builds, were faster by up to
1.4% (se_e2_r on four frames of 88 atoms), but for the hybrid with se_e3 on
one frame (0.56% slower, its control 1.95%) and the water frame of 192
atoms (0.09% slower), the control moving by −0.5 to +2.4%; of the passes
that the host now sums instead of the device
(384 to 528 centers), the float32 frames of 88 atoms six at a time were
0.68% slower, the others level (−0.43 to −0.01%); the passes of 576 centers
and more, the same code in both builds, moved by −0.8 to +0.7%, their
control by −0.6 to +0.9%. On the small cases (`against_the_host_path_small`),
three rounds, the least of each, µs:

| Case | Centers | Host path | This change | Host path again | Change / host path | Again / host path |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| se_e2_a f32, 88 ×1 | 88 | 139.3 | 138.3 | 138.3 | −0.7% | −0.7% |
| se_e2_a f32, 88 ×4 | 352 | 255.0 | 254.1 | 259.1 | −0.3% | +1.6% |
| se_e2_a f32, 88 ×12 | 1,056 | 562.0 | 567.9 | 564.7 | +1.0% | +0.5% |
| se_e2_a f32, 169 ×1 | 169 | 172.0 | 170.8 | 172.8 | −0.7% | +0.5% |
| se_e2_a f32, 169 ×3 | 507 | 325.9 | 328.9 | 327.0 | +0.9% | +0.3% |
| se_e2_a f32, 224 ×1 | 224 | 191.0 | 190.3 | 191.8 | −0.4% | +0.4% |
| se_e2_a f32, 224 ×4 | 896 | 511.3 | 514.3 | 512.2 | +0.6% | +0.2% |
| se_e2_a f64, 88 ×1 | 88 | 399.4 | 395.4 | 398.6 | −1.0% | −0.2% |
| se_e2_a f64, 88 ×4 | 352 | 1,079.4 | 1,072.5 | 1,077.3 | −0.6% | −0.2% |
| se_e2_r f32, 88 ×1 | 88 | 109.5 | 107.7 | 109.0 | −1.6% | −0.5% |
| se_e2_r f32, 88 ×4 | 352 | 182.5 | 177.7 | 181.5 | −2.6% | −0.5% |
| se_e2_a with se_e3 f32, 88 ×1 | 88 | 203.4 | 203.5 | 203.0 | +0.0% | −0.2% |
| committee of four f32, 88 ×1 | 352 | 303.3 | 300.4 | 303.3 | −1.0% | −0.0% |
| committee of four f32, 224 ×1 | 896 | 495.5 | 496.9 | 497.2 | +0.3% | +0.4% |
| water se_e2_a f32, 192 ×1 | 192 | 182.5 | 181.6 | 182.5 | −0.5% | −0.0% |
| water se_e2_a f32, 192 ×4 | 768 | 452.6 | 451.4 | 453.4 | −0.3% | +0.2% |
| water se_e2_a f32, 1,536 ×1 | 1,536 | 608.6 | 610.3 | 610.0 | +0.3% | +0.2% |

On the water frames, se_e2_a in float32 with tables
(`against_the_host_path_water`, three rounds), an evaluation of 192 atoms
took 0.5% less; those of 1,536, 12,288 and 98,304 atoms, the same code in
both builds, came out 0.5, 0.5 and 0.8% above the host path, the control
0.2% below, 0.2% below and level; five more rounds at 1,536 and 98,304 atoms
(`against_the_host_path_water_again`) had them 0.7 and 0.1% above, the
control 0.5 and 0.2% above.

**Both ways still agree to the bit** (`device_and_host_sums_agree`): on the
nine cases of the section after this one, the energies and virials of the
two ways were identical in every evaluation of this change, the forces
within 9.0e-15 eV/Å. The test of the host's sums against the kernel step by
step (`the_host_sums_the_frames_as_the_kernel_does`) has a second layout,
segments of 12, 20, 9, 17, 31 and 33 atoms, whose blocks have 9 to 31
lanes of a warp with atoms (or all 32, the first with the atoms of two
threads): with the steps within the warp over part of the lanes left out at
the offsets of 16 and 8, the test failed on that layout and passed on the
first one. With the threshold at 576 the committee of three in
`a_committee_matches_its_members_alone` (783 centers) still has its sums
formed by the device, its first two members (522) by the host.
compute-sanitizer was not run again: no kernel changed.

# The host's share of a large frame, 2026-11-22

An evaluation of a large frame waits for the host. At 12,288 water atoms
(se_e2_a in float32 with tables) one took 3.1 ms, and a probe build that
read the host's clock between its steps (`--bench`, medians over 200
evaluations) found the device idle for some 700 µs of it (3.11 ms less the
2.32 ms of its step `download`, in which the host waits for the device's
queued work and the copy, and the 0.10 ms of `model issued`): before the
first device call the host matched the species of the atoms to the model's
types (76 µs), sorted the atoms by type (26) and allocated the results (15);
it packed the input of the neighbor search (135) and uploaded it (25); after
the copy back it read the status of the atoms (16), built the outputs (9),
added up the atomic energies (29) and gathered the forces and added up the
virials (85), checked them (9), and spent 44 freeing what the evaluation had
allocated. These steps add up to about 470 µs; the rest is the probe's other
host steps (23 µs) and the 195 µs by which the medians of the steps fall
short of the evaluation's time. At 98,304 atoms the same steps took 633,
483, 32, 1,153, 284, 129, 99, 300, 891, 72 and 366 µs. The runs of this
section are in the record `host-path-rtx4090-2026-11-22.json`, under the
keys named in parentheses (these under `host_steps`).

The copy back went to a fresh `Vec` every time: through the driver's
staging buffer into pages the system had to supply. The device's time from
the end of the force kernel to the results on the host (`download`, by the
marks of `--profile`) was 264 µs at 12,288 atoms that way, 142 into a `Vec`
used again and 89 into page-locked memory kept from one evaluation to the
next; at 1,536 atoms 48, 47 and 39, at 192 atoms 24, 23 and 21 (three
rounds, `download_modes`). cudarc's own page-locked buffers are
write-combined, which makes every read of the host go to memory, so the
buffer is allocated cached through the driver (`omnimd_gpu::HostBuffer`,
`Device::download_into`).

What changed, in this order:

1. The results go into a page-locked buffer kept by the potential; the
   species are matched to the types by one integer compare an atom (a name
   of one or two bytes as one integer: the type map is checked to hold
   element symbols, all that short, and a longer name matches nothing), the
   positions checked for finite values without a stop at the first, and the
   buffers of the sort by type kept between evaluations.
2. The sums of every frame, its energy by type and its virial, are formed
   on the device (`frame_sums_impl`): the atoms of a frame of one type in
   segments of at most 256, a block of 128 threads for each segment and
   model, the ten sums of a block across its warps once, and the last block
   of a frame to be done adds up the segments of the frame in their order.
   Only the forces, these sums and the status of each frame then go back:
   at 12,288 atoms 0.30 MB instead of 1.28. A frame's sums depend neither
   on the frames around it in a batch nor on the chunks of the pass. A
   first version with one block a frame, its sums reduced one after the
   other across the block (double precision runs at 1/64 of single on this
   card), made the device's time from the end of the force kernel to the
   results on the host longer, not shorter: 95.8 µs at 12,288 atoms against
   88.8 for the copy of everything, 32.9 against 22.5 at 192 (medians of
   three rounds, `first_version_one_block_a_frame`). With segments of at
   most 256 atoms and the ten sums of a block reduced at once it took 77.0
   against 93.7, and 26.8 against 21.9 at 192 (`segments`): the device's
   sums saved time at the large frame and cost time at the small one,
   hence item 3.
3. A pass of fewer than 384 centers (atoms times models) copies the whole
   buffer back and has the host form the same sums, in the order of the
   kernel and so to the same bits (`frame_sums_on_host`,
   `DEVICE_SUMS_CENTERS`): below that number the device's sums measured
   slower (below).

**Both ways of the sums agree to the bit.** The energies and virials of the
two ways (`--device-sums 0` against `--device-sums 1000000000`, with the
force blocks forming their sums in shared memory so that the virial of a
center is the same in every pass) were identical in every evaluation of
nine cases: HAP se_e2_a in float32 and float64, with tables and without,
one frame at a time and in batches of 3 to 5 frames, a committee of four,
chunks of 60 atoms; HAP se_e2_r and the HAP hybrid with se_e3 in batches;
the water frame of 1,536 atoms (512 and 1,024 atoms of the two types, so
two and four segments) in float64 and in float32 with chunks of 500 atoms.
The forces, which the force blocks add to with atomics, differed by up to
7.8e-15 eV/Å (`device_and_host_sums_agree`, the final build). The tests
check the same on every run: `the_device_and_the_host_sum_the_frames_alike`
on a batch with a frame of 1,000 atoms in several segments of each type,
every frame alone against the batch, and coincident atoms deep in that
frame (the 435th atom of one type, the 297th of the other) named in the
error on either path; `the_device_sums_the_frames_alike_in_every_pass`, 800
passes of the device each against the host's sums (the blocks of a frame
finish in another order every pass, and the last one reads what the others
wrote); `the_device_sums_large_frames_alike_every_time`, a frame of 12,167
atoms (48 segments) in 80 passes, and by hand one of 97,336 atoms (381
segments) in 20 (an ignored test; it passed again at `ff39ef0` on 2027-01-02,
under Windows on one RTX 4090). On the final build compute-sanitizer's memcheck, racecheck
and synccheck found nothing (racecheck in its default report, which
showed nothing for a race planted in a force kernel either: see
2026-11-23) in the first of these, in
`a_batch_of_frames_matches_each_frame_alone` and
`a_committee_matches_its_members_alone`, and in
`results_come_back_through_page_locked_memory`, the test of the copy into
page-locked memory.

**What the review found.** Four reviewers and their verifiers (a workflow
of seven agents) confirmed two faults of `Device::download_into`, neither
reachable from the potential, which always copies with the device it was
made with, right after a launch that binds the device's context: it bound
the context only when the buffer grew, so a copy from another thread could
fail for want of a current context; and the buffer kept the context of the
handle that made it while its memory was allocated in the context of the
device that grew it, which with two GPUs could free that memory under the
buffer. The copy now binds the context every time, and a buffer of another
context is freed there and allocated again. The test of the status of
each frame on the device's path had only frames in which every atom or
none was flagged; a comment miscounted the atoms of a type; a doc misstated
the shared memory of the kernel: all mended. After the review the copy
also went through the raw pointer, the slice of the buffer formed only
once the copy has written it (new page-locked memory is uninitialized).

**Where the device's sums pay** (`crossover`): one build (final-a, which
differs from the final build only in forming the slice of the copy back
before the copy instead of after it, the same driver call) with the sums
on the device (`--device-sums 0`), on the host (`--device-sums
1000000000`) and on the device again as control, alternated, five rounds,
least of each, µs; HAP models but where water is named, all with tables;
"host / device" is positive where the device's sums were faster:

| Case | Centers | Device | Host | Device again | Host / device | Again / device |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| se_e2_a f32, 88 ×1 | 88 | 145.1 | 138.7 | 146.0 | −4.39% | +0.64% |
| se_e2_a f32, 88 ×2 | 176 | 174.1 | 171.7 | 173.8 | −1.38% | −0.15% |
| se_e2_a f32, 88 ×3 | 264 | 226.6 | 224.9 | 225.7 | −0.73% | −0.39% |
| se_e2_a f32, 88 ×4 | 352 | 254.7 | 256.2 | 254.4 | +0.61% | −0.10% |
| se_e2_a f32, 88 ×5 | 440 | 294.2 | 296.9 | 294.4 | +0.91% | +0.06% |
| se_e2_a f32, 88 ×6 | 528 | 345.7 | 351.6 | 346.9 | +1.72% | +0.36% |
| se_e2_a f32, 88 ×8 | 704 | 409.8 | 423.5 | 412.6 | +3.35% | +0.68% |
| se_e2_a f32, 88 ×12 | 1,056 | 566.7 | 604.7 | 567.2 | +6.71% | +0.08% |
| se_e2_a f64, 88 ×1 | 88 | 400.7 | 396.4 | 403.1 | −1.07% | +0.59% |
| se_e2_a f64, 88 ×2 | 176 | 693.6 | 692.7 | 697.2 | −0.13% | +0.51% |
| se_e2_a f64, 88 ×3 | 264 | 1,013.1 | 1,018.4 | 1,017.3 | +0.52% | +0.41% |
| se_e2_a f64, 88 ×4 | 352 | 1,072.7 | 1,076.8 | 1,077.4 | +0.38% | +0.43% |
| se_e2_a f64, 88 ×6 | 528 | 1,678.5 | 1,694.9 | 1,687.6 | +0.97% | +0.54% |
| se_e2_a f64, 88 ×8 | 704 | 2,076.9 | 2,079.4 | 2,085.6 | +0.12% | +0.42% |
| se_e2_a f32, 224 ×1 | 224 | 193.6 | 190.2 | 192.6 | −1.78% | −0.53% |
| se_e2_a f32, 224 ×2 | 448 | 300.7 | 301.4 | 298.8 | +0.22% | −0.63% |
| se_e2_a f32, 224 ×3 | 672 | 405.8 | 410.1 | 405.3 | +1.07% | −0.11% |
| se_e2_a f32, 224 ×4 | 896 | 512.1 | 523.3 | 512.1 | +2.18% | −0.01% |
| se_e2_r f32, 88 ×1 | 88 | 114.8 | 110.1 | 115.9 | −4.14% | +0.93% |
| se_e2_r f32, 88 ×2 | 176 | 142.9 | 141.8 | 144.1 | −0.80% | +0.83% |
| se_e2_r f32, 88 ×4 | 352 | 178.1 | 180.9 | 178.3 | +1.57% | +0.13% |
| se_e2_r f32, 88 ×8 | 704 | 303.4 | 312.4 | 302.5 | +2.95% | −0.29% |
| se_e2_a with se_e3 f32, 88 ×1 | 88 | 222.0 | 209.2 | 220.6 | −5.78% | −0.60% |
| se_e2_a with se_e3 f32, 88 ×2 | 176 | 256.0 | 248.2 | 255.0 | −3.05% | −0.39% |
| se_e2_a with se_e3 f32, 88 ×4 | 352 | 346.0 | 347.2 | 346.1 | +0.36% | +0.02% |
| se_e2_a with se_e3 f32, 88 ×8 | 704 | 579.7 | 591.4 | 582.5 | +2.02% | +0.48% |
| committee of two f32, 88 ×1 | 176 | 178.2 | 177.8 | 177.7 | −0.25% | −0.30% |
| committee of two f32, 88 ×2 | 352 | 249.9 | 250.7 | 250.0 | +0.31% | +0.05% |
| committee of two f32, 88 ×4 | 704 | 416.5 | 427.3 | 416.7 | +2.60% | +0.05% |
| committee of four f32, 88 ×1 | 352 | 300.3 | 303.0 | 300.8 | +0.91% | +0.18% |
| committee of four f32, 88 ×2 | 704 | 432.2 | 439.1 | 432.5 | +1.60% | +0.08% |
| committee of four f32, 169 ×1 | 676 | 441.1 | 444.3 | 441.6 | +0.74% | +0.13% |
| water se_e2_a f32, 192 ×1 | 192 | 184.6 | 181.8 | 184.9 | −1.53% | +0.17% |
| water se_e2_a f32, 192 ×2 | 384 | 269.0 | 269.9 | 269.1 | +0.35% | +0.05% |
| water se_e2_a f32, 192 ×3 | 576 | 367.9 | 372.6 | 368.8 | +1.30% | +0.25% |
| water se_e2_a f32, 192 ×4 | 768 | 458.0 | 456.9 | 458.3 | −0.24% | +0.07% |

The control stayed within 0.93% of the first run. The host's sums were
faster up to 224 centers (by 0.13 to 5.8%), the two within 0.73% at 264,
and the device's faster at 352 (by 0.31 to 1.6%), at 384 (0.35%) and above
(by 0.12 to 6.7%), but for the water frames at 768 centers, 0.24% slower.
A first run of four rounds without control (`crossover_first`) had the
device 4.2% faster there and the two within 0.69% at 352. The threshold
stays at 384, the fewest centers at which the device's sums were faster in
both runs. On the device's path a batch whose frames change from pass to
pass uploads the layout of its sums again (one more small copy), which
these runs, with the same frames every pass, do not have.

In an nsys trace, not kept in the record, of the 88-atom frame of the HAP
hybrid the kernel took 5.4 µs of the device, 1.3 µs after the force kernel,
and the copy back 1.9 µs either way (2,240 bytes against 9,616); the
device's span of an evaluation was 192.8 µs with the kernel and 185.1
without it.

**Before and after** (`final`): the build before (46a9a91, "base"), a
build on the way ("a1": the results in page-locked memory, the species
matched by integer keys, the sort's buffers kept, the host forming every
sum as before), this change ("final") and the build before again as
control, five rounds, the builds in order and reversed every other round;
the water frames, se_e2_a in float32 with tables; the least time of an
evaluation, µs:

| Atoms | Base | a1 | Final | Base again | Final / base | Again / base |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 192 | 182.7 | 181.3 | 182.5 | 182.9 | −0.1% | +0.1% |
| 1,536 | 649.2 | 639.5 | 612.1 | 647.0 | −5.7% | −0.3% |
| 12,288 | 3,066.4 | 2,841.3 | 2,758.3 | 3,071.6 | −10.0% | +0.2% |
| 98,304 | 24,466.7 | 22,657.8 | 22,051.1 | 24,613.7 | −9.9% | +0.6% |

The device's time from the end of the force kernel to the results on the
host (by marks), the host's work after the copy back and its work before
the first device call, each cell the three in that order, medians of the
five rounds, µs:

| Atoms | Base | a1 | Final | Base again |
| ---: | ---: | ---: | ---: | ---: |
| 192 | 23 / 7 / 2 | 20 / 7 / 2 | 20 / 8 / 2 | 24 / 7 / 2 |
| 1,536 | 47 / 24 / 14 | 38 / 24 / 10 | 38 / 15 / 10 | 47 / 24 / 14 |
| 12,288 | 251 / 198 / 106 | 86 / 164 / 77 | 72 / 97 / 71 | 258 / 203 / 109 |
| 98,304 | 1,418 / 1,820 / 1,080 | 442 / 1,515 / 670 | 293 / 907 / 661 | 1,404 / 1,854 / 1,103 |

From 1,536 atoms on, the change took 5.7 to 10.0% off an evaluation, the
control within 0.6% of the build before. At 12,288 atoms the copy back took
165 µs less with the page-locked memory (a1) and 14 less again with the
device's sums, the host's work after it 34 µs less in a1 and 68 less again
in the final build, which reads the sums of the frame instead of adding up
the energies and virials of its atoms, and the host's work before the
first device call 30 and 6 µs less. At 98,304 atoms the three went from
1,418, 1,820 and 1,080 µs to 293, 907 and 661.

**Small frames and committees** (`small`): the same four builds on the
frames of the HAP pipeline and the small water frames, three rounds, one
process per build, case and round; "×4" is a batch of four copies of the
frame; HAP models but where water is named, all with tables; least of
each, µs:

| Case | Centers | Base | a1 | Final | Base again | Final / base | Again / base |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| se_e2_a f32, 88 ×1 | 88 | 141.2 | 138.3 | 139.8 | 139.7 | −1.0% | −1.1% |
| se_e2_a f32, 88 ×4 | 352 | 253.2 | 252.8 | 254.7 | 255.0 | +0.6% | +0.7% |
| se_e2_a f32, 88 ×12 | 1,056 | 600.5 | 593.2 | 562.0 | 600.3 | −6.4% | −0.0% |
| se_e2_a f32, 169 ×1 | 169 | 173.2 | 171.2 | 170.9 | 171.8 | −1.3% | −0.8% |
| se_e2_a f32, 169 ×3 | 507 | 330.8 | 327.9 | 327.1 | 330.1 | −1.1% | −0.2% |
| se_e2_a f32, 224 ×1 | 224 | 191.5 | 189.2 | 190.9 | 191.8 | −0.3% | +0.2% |
| se_e2_a f32, 224 ×4 | 896 | 523.4 | 518.1 | 513.6 | 522.3 | −1.9% | −0.2% |
| se_e2_a f64, 88 ×1 | 88 | 399.0 | 395.5 | 398.7 | 399.6 | −0.1% | +0.2% |
| se_e2_a f64, 88 ×4 | 352 | 1,075.5 | 1,074.9 | 1,075.2 | 1,075.0 | −0.0% | −0.1% |
| se_e2_r f32, 88 ×1 | 88 | 109.2 | 108.5 | 108.2 | 110.4 | −0.9% | +1.1% |
| se_e2_r f32, 88 ×4 | 352 | 181.8 | 177.2 | 179.1 | 180.3 | −1.5% | −0.9% |
| se_e2_a with se_e3 f32, 88 ×1 | 88 | 203.7 | 202.4 | 205.3 | 203.7 | +0.8% | −0.0% |
| committee of four f32, 88 ×1 | 352 | 299.1 | 299.4 | 302.1 | 302.0 | +1.0% | +1.0% |
| committee of four f32, 224 ×1 | 896 | 515.9 | 506.3 | 505.6 | 507.7 | −2.0% | −1.6% |
| water se_e2_a f32, 192 ×1 | 192 | 183.2 | 182.2 | 182.3 | 183.9 | −0.5% | +0.4% |
| water se_e2_a f32, 192 ×4 | 768 | 464.7 | 467.2 | 452.9 | 474.9 | −2.5% | +2.2% |
| water se_e2_a f32, 1,536 ×1 | 1,536 | 648.2 | 636.8 | 614.5 | 647.1 | −5.2% | −0.2% |

The control moved by −1.6 to +2.2% against the build before, the final
build by −6.4 to +1.0%. With 384 centers or more, where the device forms
the sums, it was faster by 1.1 to 6.4%; with fewer, where the host forms
them in the kernel's order, it was within −1.5 to +1.0% of the build
before, the control within −1.1 to +1.1%. One case came out above the
control, the hybrid with se_e3 (+0.8%, the control −0.0%), and one level
with it, the committee of four on 88 atoms (+1.0%). Seven more rounds of
those (`small_recheck`):

| Case | Centers | Base | a1 | Final | Base again | Final / base | Again / base |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| se_e2_a with se_e3 f32, 88 ×1 | 88 | 204.2 | 202.5 | 203.6 | 203.0 | −0.3% | −0.6% |
| committee of four f32, 88 ×1 | 352 | 300.7 | 298.1 | 302.1 | 299.6 | +0.5% | −0.3% |
| committee of four f32, 224 ×1 | 896 | 507.8 | 502.9 | 501.2 | 508.5 | −1.3% | +0.1% |

The hybrid was within the control. The committee of four on 88 atoms (352
centers, below the threshold) was 0.5% slower than the build before and
1.4% slower than a1, the control 0.3% faster. Its profile
(`host_finish_small`, five rounds, medians) has the difference in the
host's work after the copy back: 8.6 µs in the build before, 9.0 in a1 and
12.3 in the final build, whose copy back took 3.1 µs less than the build
before's (28.2 against 31.3); with one model on the frame 5.1, 5.3 and 6.1
µs. Below the threshold, then, the sums in the kernel's order (the threads
of a block, then the lanes of its warps) cost the host more than the plain
sums of a1 did, and take a1's gain back; a faster form of the same order,
with the threshold measured again, is the next change.

**The largest frame** (`largest`): the water frame of 98,304 atoms on the
build before and the final build, with the same arguments. In float32 with
tables, and in float32 with one pair 0.3 Å apart so that the evaluation
leaves the tables for the exact nets in chunks, the energies were the same
to the bit; in float64 with tables they differed by 9.3e-10 eV of 5.1e6.
The forces, which the force kernel adds to with atomics in no fixed order,
differed by at most 5.6e-17 eV/Å, the virials by 7.0e-12 eV of 78. An
evaluation in float32 with tables took 24.45 ms before and 21.90 after
(the least of two runs of 20 evaluations each, alternated).

# omniMD and DeePMD-kit timed in one session, 2026-11-22

The comparison with DeePMD-kit in the top-level README had numbers of
different days, builds and protocols: omniMD's of 2026-11-10, DeePMD-kit's
from NVE dynamics of 2026-11-09 and 11-10 (in which the atoms of the
untrained model fall into each other sooner or later; see 2026-11-16), and
for the other descriptors times of 11-15 to 11-18. A new driver,
`bench_alternated.py`, timed both engines in one session instead, taking
turns, with DeePMD-kit's atoms held, and the README's table and bullets
quoted it until the session of [2026-12-30](#omnimd-and-deepmd-kit-timed-in-turn-2026-12-30) (record `omnimd-deepmd-alternated-rtx4090-2026-11-22.json`, 13:11
to 14:20). omniMD is `omnimd-native-gpu-eval` of 04ac051 (sha256
e06fc6c2…), DeePMD-kit the image of 3.1.3 (ID sha256:452bf3f7…, digest
sha256:796701c3…: LAMMPS 29 Aug 2024, deepmd-kit a170962, the PyTorch
backend), both on the RTX 4090.

**How.** A round has three slots: omniMD, DeePMD-kit and omniMD again, in
reverse order every other round, and within DeePMD-kit's slot the order of
its `bench_deepmd.py` invocations with it (the LAMMPS runs inside one keep
theirs: float64 before float32, the sizes ascending). omniMD's repeat is
the control: what the machine adds between two runs of the same thing. An
omniMD sample is one process of `omnimd-native-gpu-eval --bench K`, K
chosen in a pilot pass so that the K evaluations take about two seconds
(from 3 for se_e3 at 98,304 atoms to 10,549 for se_e2_a at 192 in float32
with tables); a DeePMD-kit sample is one LAMMPS run of 1,000, 130 or 50
steps (192, 1,536, 12,288 atoms) after 20 untimed ones, with a time step of
1e-6 fs. The se_e2_a model had five rounds, the other descriptors three;
what DeePMD-kit takes minutes for or cannot run (98,304 atoms, se_e3 in
float64 at 1,536) ran once, at the end. Of each case the least sample is
kept, the median beside it below (in parentheses). Before every slot the
driver waited until no container ran and the busy check printed nothing,
and ran the check again after the slot. The check was
`tools/ht/gpu_busy.ps1` of the build directory (`--busy-check`; this
record does not name it, the driver records it since): one sample of the
card's 3D engines that lists every process above 30% except the desktop's
own and those named like this work's (omniMD, Python, `lmp`, `dp`, cargo's
test binaries, Docker's `vmmem` and `vmwp`), so a job of those names, or a
light one, would pass it. `nvidia-smi` sampled the card every 500 ms. The
evaluator ran on the performance cores (mask 0xfffc); Docker's VM was not
held.

**se_e2_a**, ms per evaluation, least (median), and DeePMD-kit's least over
omniMD's:

| atoms | precision | DeePMD-kit | omniMD | ratio | DeePMD-kit, tables | omniMD, tables | ratio |
|---:|---|---:|---:|---:|---:|---:|---:|
| 192 | float64 | 10.9 (11.0) | 1.24 (1.25) | 8.7× | 8.38 (8.45) | 0.721 (0.723) | 11.6× |
| 192 | float32 | 8.46 (8.62) | 0.243 (0.245) | 34.8× | 7.21 (7.43) | 0.184 (0.185) | 39.1× |
| 1,536 | float64 | 39.7 (40.1) | 8.38 (8.41) | 4.7× | 20.7 (20.8) | 4.54 (4.57) | 4.6× |
| 1,536 | float32 | 11.0 (11.3) | 1.26 (1.26) | 8.8× | 8.05 (8.20) | 0.655 (0.663) | 12.3× |
| 12,288 | float64 | 277 (278) | 65.6 (65.7) | 4.2× | 115 (116) | 34.8 (34.8) | 3.3× |
| 12,288 | float32 | 59.1 (59.4) | 7.68 (7.69) | 7.7× | 23.9 (24.2) | 3.08 (3.09) | 7.8× |
| 98,304 | float64 | out of memory | 522 (523) | - | out of memory | 275 (276) | - |
| 98,304 | float32 | out of memory | 60.3 (60.5) | - | out of memory | 24.6 (24.6) | - |

**The other descriptors**, the same way. DeePMD-kit's tables of se_e3 are
not a baseline (2026-11-16), so neither se_e3 nor the hybrid with it has
them; "timeout" is no result within the 1,500 s of the run:

| model | atoms | precision | DeePMD-kit | omniMD | ratio | DeePMD-kit, tables | omniMD, tables | ratio |
|---|---:|---|---:|---:|---:|---:|---:|---:|
| se_e3 | 192 | float64 | 88.5 (88.7) | 9.42 (9.43) | 9.4× | - | 1.13 (1.13) | - |
| se_e3 | 192 | float32 | 27.5 (27.6) | 1.93 (1.94) | 14.2× | - | 0.415 (0.415) | - |
| se_e3 | 1,536 | float64 | timeout | 70.1 (70.2) | - | - | 6.70 (6.72) | - |
| se_e3 | 1,536 | float32 | 209 (209) | 13.4 (13.5) | 15.6× | - | 2.34 (2.35) | - |
| se_e3 | 98,304 | float32 | - | 833 (833) | - | - | 143 (143) | - |
| hybrid | 192 | float32 | 11.0 (11.3) | 0.299 (0.301) | 36.9× | 9.07 (9.40) | 0.228 (0.229) | 39.8× |
| hybrid | 1,536 | float32 | 13.8 (14.2) | 1.46 (1.46) | 9.5× | 9.76 (10.3) | 0.922 (0.922) | 10.6× |
| hybrid | 12,288 | float32 | 72.2 (72.6) | 9.03 (9.03) | 8.0× | 32.3 (32.5) | 5.03 (5.06) | 6.4× |
| hybrid | 98,304 | float32 | out of memory | 70.8 (70.8) | - | out of memory | 39.6 (39.8) | - |
| hybrid_e3 | 192 | float32 | 12.3 (12.8) | 0.447 (0.453) | 27.5× | - | 0.259 (0.259) | - |
| hybrid_e3 | 1,536 | float32 | 35.8 (36.0) | 2.73 (2.73) | 13.1× | - | 0.974 (0.975) | - |
| hybrid_e3 | 12,288 | float32 | - | 18.7 (18.8) | - | - | 5.13 (5.14) | - |

**The machine.** The controls stayed between −1.6% and +1.1% in all 40
cases, beyond 1% in three (the hybrid at 1,536 atoms with the nets, −1.6%;
se_e2_a at 1,536 in float32 with tables, −1.3%; hybrid_e3 at 192 with the
nets, +1.1%). A median exceeded its least by at most 5.3% (DeePMD-kit's
hybrid at 1,536 atoms with tables). No slot waited for the card, and the
check after every slot printed nothing. The median SM clock of every timed
slot was 2,760 or 2,775 MHz, and the card stayed at or below 69 °C. In
every LAMMPS run that ended, the timed run rebuilt no neighbor list, `Pair`
took 99.19% of the loop or more, and the temperature stayed at 300 K
(299.99973 to 300.00104).

**What DeePMD-kit did not finish.** At 98,304 atoms all six runs (se_e2_a in
both precisions with and without tables, the hybrid in float32 with and
without) stopped at their first evaluation with "CUDA out of memory. Tried
to allocate 115.96 GiB" from PyTorch, the same request in all six. se_e3 in
float64 at 1,536 atoms took 208.4 s for its 20 untimed steps and gave no
result within the 1,500 s of the run; the memory in use on the card reached
23,355 of its 24,564 MiB, at a load of 100%. (The 6,494 ms a step of
2026-11-15 were NVE, and the log of that run was later overwritten.)

**Agreement** with DeePMD-kit's CPU float64 result, and of omniMD's other
modes with its own float64 nets, at the sizes of each reference (eV per
atom, eV/Å, eV):

| model | atoms | precision | embedding | energy per atom | force, largest | virial, largest | force against omniMD float64 nets |
|---|---:|---|---|---:|---:|---:|---:|
| se_e2_a | 192 | float64 | nets | 0.0e+00 | 1.8e-17 | 6.1e-16 | - |
| se_e2_a | 192 | float64 | tables | 0.0e+00 | 1.2e-14 | 4.5e-13 | 1.2e-14 |
| se_e2_a | 192 | float32 | nets | 4.8e-09 | 4.7e-09 | 1.5e-07 | 4.7e-09 |
| se_e2_a | 192 | float32 | tables | 5.3e-09 | 4.2e-09 | 1.4e-07 | 4.2e-09 |
| se_e2_a | 1,536 | float64 | nets | 0.0e+00 | 1.6e-17 | 3.6e-15 | - |
| se_e2_a | 1,536 | float64 | tables | 0.0e+00 | 1.2e-14 | 3.6e-12 | 1.2e-14 |
| se_e2_a | 1,536 | float32 | nets | 4.7e-09 | 8.2e-09 | 2.1e-06 | 8.2e-09 |
| se_e2_a | 1,536 | float32 | tables | 5.0e-09 | 7.0e-09 | 2.2e-06 | 7.0e-09 |
| se_e3 | 192 | float64 | nets | 9.5e-15 | 5.9e-17 | 2.7e-15 | - |
| se_e3 | 192 | float64 | tables | 9.5e-15 | 6.8e-14 | 4.1e-13 | 6.8e-14 |
| se_e3 | 192 | float32 | nets | 5.7e-09 | 9.2e-09 | 4.1e-07 | 9.2e-09 |
| se_e3 | 192 | float32 | tables | 4.5e-09 | 9.1e-09 | 3.5e-08 | 9.1e-09 |
| hybrid | 192 | float64 | nets | 0.0e+00 | 7.3e-17 | 5.8e-16 | - |
| hybrid | 192 | float64 | tables | 0.0e+00 | 1.9e-13 | 6.6e-12 | 1.9e-13 |
| hybrid | 192 | float32 | nets | 8.1e-09 | 2.4e-08 | 3.2e-07 | 2.4e-08 |
| hybrid | 192 | float32 | tables | 5.6e-09 | 2.1e-08 | 2.0e-07 | 2.1e-08 |
| hybrid | 1,536 | float64 | nets | 0.0e+00 | 9.0e-17 | 3.4e-14 | - |
| hybrid | 1,536 | float64 | tables | 0.0e+00 | 1.9e-13 | 5.3e-11 | 1.9e-13 |
| hybrid | 1,536 | float32 | nets | 7.8e-09 | 3.6e-08 | 2.5e-06 | 3.6e-08 |
| hybrid | 1,536 | float32 | tables | 6.0e-09 | 2.6e-08 | 1.2e-06 | 2.6e-08 |
| hybrid_e3 | 192 | float64 | nets | 9.5e-15 | 2.5e-16 | 1.8e-15 | - |
| hybrid_e3 | 192 | float64 | tables | 9.5e-15 | 2.9e-13 | 3.8e-12 | 2.9e-13 |
| hybrid_e3 | 192 | float32 | nets | 5.0e-09 | 2.7e-08 | 3.3e-07 | 2.7e-08 |
| hybrid_e3 | 192 | float32 | tables | 5.3e-09 | 3.3e-08 | 1.5e-07 | 3.3e-08 |
| hybrid_e3 | 1,536 | float64 | nets | 0.0e+00 | 1.9e-16 | 9.9e-14 | - |
| hybrid_e3 | 1,536 | float64 | tables | 0.0e+00 | 2.9e-13 | 3.0e-11 | 2.9e-13 |
| hybrid_e3 | 1,536 | float32 | nets | 5.0e-09 | 3.9e-08 | 3.4e-06 | 3.9e-08 |
| hybrid_e3 | 1,536 | float32 | tables | 5.8e-09 | 3.7e-08 | 2.2e-06 | 3.7e-08 |

**Not alike.**
- LAMMPS with the atoms held never rebuilds its neighbor list (its default
  skin of 2 Å, neighbors to 8 Å: 222 an atom), while each omniMD evaluation
  bins the atoms on the host, searches their neighbors on the device and
  downloads energy, forces and virial.
- DeePMD-kit runs in Docker Desktop's Linux VM, omniMD on Windows; the host
  side of DeePMD-kit's runs was not held to any cores.
- DeePMD-kit's float32 is a model built in float32 (`make_water_case.py`);
  omniMD runs the networks of the float64 model in float32, with geometry,
  reductions, forces and virial in float64.
- DeePMD-kit's tables (`compress_deepmd.py`) have uniform steps; omniMD's
  are pieces of uneven length within a tolerance of each net. The kernels
  of se_e3 read them themselves in either precision; those of se_e2_a look
  them up in float32 and read the values a kernel of the tables stored in
  float64, as those of se_e2_r (in the hybrid) do in both.
- For se_e3 omniMD evaluates the embedding net once for each pair of
  neighbors, DeePMD-kit for every pair of slots (4.2 times as many here;
  2026-11-16).
- A LAMMPS sample is one run of 1,000 to 50 steps (a second to a minute
  and a half), an omniMD sample about two seconds of evaluations in one
  process.

**Against the README's numbers before** (2026-11-09 and 11-10, DeePMD-kit in
NVE): DeePMD-kit's times are 2.4% to 26% lower held (192 atoms in float32
10.4 → 8.46 ms, 12,288 atoms with tables 32.5 → 23.9), omniMD's 13% to 73%
lower from the work on its kernels since (192 atoms in float32 0.70 →
0.243 ms, 12,288 atoms with tables 10.4 → 3.08, 98,304 atoms in float32
118 → 60.3). The README had 14.2 ms for omniMD at 12,288 atoms in float32,
where its record has 14.149 (corrected below).

# The force kernels take the blocks the device keeps at once, 2026-11-22

The force kernel of se_e2_a and se_e2_r runs a block for each center and
model, and two limits of centers chose how it was launched: blocks of 256
threads instead of 128 up to 352 centers in float32 and 224 in float64
(`WIDE_FORCE_CENTERS_F32` and `_F64`), and for se_e2_a the twelve sums of a
block formed across its warps in shared memory up to 352
(`BLOCK_SUMS_CENTERS`). Once the kernels of se_e2_a looked their tables up
(2026-11-21), a block took more shared memory, and no one number of centers
served both the HAP and the water model. Both limits stood for one thing:
how many blocks of the pass the device keeps at once. The driver says that
for a kernel, a size of block and its shared memory
(`cuOccupancyMaxActiveBlocksPerMultiprocessor`); times the 128
multiprocessors it is how many blocks a pass can have before a second wave
of them. Each two-body descriptor now asks it for its force kernels (for
se_e2_a both the one that reads stored values and the one that looks the
tables up; se_e2_r has only the first) in four ways: wide blocks with the
sums across the warps, narrow ones with them, wide ones without, narrow
ones without. A pass takes the first way that keeps all its blocks at once,
and past every way the narrow blocks, with the sums for se_e2_r only
(`native::gpu_model::force_way`). In two runs, the choice changed in 31 of
the 64 cases measured: in float32 all 23 got shorter, by 0.4% to 4.1%, and
in float64 the 8 came out between 1.3% shorter and 0.4% longer. Elsewhere
the times are those of the build before within the noise of the machine.
The limits remain for a driver that does not answer, and `--wide-forces`
and `--block-sums` still set a width or the sums by centers: each its own
half of the way, the other still chosen among the ways it leaves, so the
two together force one.

**What the device keeps** of the force kernel at once, in blocks on the
card (the header line `force blocks at once` of `omnimd-native-gpu-eval`;
the se_e2_a of the hybrid has the numbers of the HAP se_e2_a model, and
se_e3 has kernels of its own). The tables are looked up by default in
float32 and stored in float64 (`--inline-tables` sets either):

| model | precision | embedding | wide, sums | narrow, sums | wide | narrow |
|---|---|---|---:|---:|---:|---:|
| HAP se_e2_a | float32 | exact, or tables stored | 384 | 512 | 384 | 896 |
| HAP se_e2_a | float32 | tables looked up | 256 | 512 | 384 | 896 |
| HAP se_e2_a | float64 | exact, or tables stored | 256 | 384 | 384 | 768 |
| HAP se_e2_a | float64 | tables looked up | 256 | 384 | 384 | 640 |
| HAP se_e2_r | both | any | 384 | 768 | 512 | 1,024 |
| water se_e2_a | float32 | exact, or tables stored | 384 | 640 | 384 | 896 |
| water se_e2_a | float32 | tables looked up | 384 | 512 | 384 | 896 |
| water se_e2_a | float64 | exact, or tables stored | 256 | 512 | 384 | 768 |
| water se_e2_a | float64 | tables looked up | 256 | 384 | 384 | 768 |
| water se_e2_r | float32 | any | 384 | 896 | 512 | 1,024 |
| water se_e2_r | float64 | any | 384 | 768 | 512 | 1,024 |

A wide block of the HAP model with lookups and the sums across its warps
keeps 34,656 bytes (33.8 KB) of shared memory, so a multiprocessor (100 KB,
1 KB reserved for each block) keeps two; the water model has fewer
neighbor slots (138 against 212; its nets are as wide) and it keeps three.
Without the sums the registers bound it in float32: the kernel takes 72 a
thread (`ptxas -v`), 2,304 a warp, so the 65,536 of a multiprocessor hold
three wide blocks or seven narrow ones; the kernel of se_e2_r takes 62,
which round to 2,048 a warp: four and eight, as the device keeps in
float64 too. In float64 the kernel of se_e2_a keeps three wide blocks
without the sums but six narrow ones (five with the lookups of the HAP
model, where shared memory bounds them), and the stored values leave room
for two wide blocks with the sums.

**Before and after** (record `force-ways-rtx4090-2026-11-22.json`): two
runs of five rounds each, alternating the build before twice (`old` and
`old again`), the new build, and the new build with each way forced
(`--wide-forces` 0 or 1000000 with `--block-sums` 0 or 1000000), least of
each, µs. The cases where the rule and the limits choose differently;
`before` is the lesser of the two runs of the build before in the second
run (which favors it), `now` the new build, `change` the one against the
other in the second run and in the first, and the last column the new
build forced to its way against forced to the way of before:

| case (centers) | before → now | before | now | change | change, first run | the two ways forced |
|---|---|---:|---:|---:|---:|---:|
| HAP se_e2_a float32 tables, 88 × 3 (264) | wide, sums → narrow, sums | 229.4 | 227.5 | −0.8% | −1.3% | −1.5% |
| HAP se_e2_a float32 tables, 88 × 4 (352) | wide, sums → narrow, sums | 265.6 | 256.3 | −3.5% | −3.5% | −3.4% |
| HAP se_e2_a float32 tables, 88 × 5 (440) | narrow → narrow, sums | 300.9 | 296.7 | −1.4% | −1.0% | −2.1% |
| HAP se_e2_a float32 tables, 169 × 2 (338) | wide, sums → narrow, sums | 263.8 | 254.4 | −3.6% | −3.3% | −4.7% |
| HAP se_e2_a float32 tables, 169 × 3 (507) | narrow → narrow, sums | 338.1 | 335.6 | −0.7% | −1.4% | −2.8% |
| HAP se_e2_a float32 tables, 224 × 2 (448) | narrow → narrow, sums | 308.2 | 303.4 | −1.6% | −2.4% | −1.7% |
| HAP se_e2_a float32 tables, 160+224 × 2 (384) | narrow → narrow, sums | 275.6 | 268.3 | −2.7% | −1.4% | −1.6% |
| HAP se_e2_a float32 exact, 88 × 5 (440) | narrow → narrow, sums | 451.9 | 447.1 | −1.0% | −1.2% | −1.4% |
| HAP se_e2_a float32 exact, 169 × 3 (507) | narrow → narrow, sums | 531.6 | 526.5 | −1.0% | −0.4% | +0.2% |
| HAP se_e2_a float32 exact, 160+224 × 2 (384) | narrow → wide, sums | 401.7 | 393.0 | −2.2% | −2.4% | −2.5% |
| HAP se_e2_a float64 tables, 80 × 3 (240) | narrow, sums → wide, sums | 719.7 | 722.5 | +0.4% | −0.5% | −0.1% |
| HAP se_e2_a float64 tables, 160+224 × 2 (384) | narrow → narrow, sums | 1,106.2 | 1,108.0 | +0.2% | −0.2% | −0.2% |
| HAP se_e2_r float32 tables, 88 × 9 (792) | narrow, sums → narrow | 343.9 | 341.9 | −0.6% | −1.4% | −1.9% |
| HAP se_e2_r float32 tables, 88 × 10 (880) | narrow, sums → narrow | 433.9 | 423.9 | −2.3% | −1.2% | −1.8% |
| HAP se_e2_r float32 tables, 88 × 11 (968) | narrow, sums → narrow | 454.5 | 452.3 | −0.5% | −1.5% | −1.7% |
| HAP se_e2_r float32 tables, 160+224 × 2 (384) | narrow, sums → wide, sums | 193.2 | 187.2 | −3.1% | −2.5% | −3.3% |
| HAP se_e2_r float64 tables, 88 × 3 (264) | narrow, sums → wide, sums | 393.9 | 394.0 | 0.0% | −0.6% | −0.7% |
| HAP se_e2_r float64 tables, 88 × 4 (352) | narrow, sums → wide, sums | 429.1 | 428.7 | −0.1% | −0.1% | +0.1% |
| HAP se_e2_r float64 tables, 88 × 9 (792) | narrow, sums → narrow | 1,006.2 | 1,000.9 | −0.5% | 0.0% | −1.7% |
| HAP se_e2_r float64 tables, 88 × 11 (968) | narrow, sums → narrow | 1,190.8 | 1,196.1 | +0.4% | +0.3% | −0.8% |
| HAP se_e2_r float64 tables, 160+224 × 2 (384) | narrow, sums → wide, sums | 453.7 | 451.0 | −0.6% | −1.3% | −1.5% |
| HAP se_e2_a with se_e3 float32 tables, 88 × 3 (264) | wide, sums → narrow, sums | 315.7 | 313.2 | −0.8% | −0.8% | −0.9% |
| HAP se_e2_a with se_e3 float32 tables, 88 × 4 (352) | wide, sums → narrow, sums | 358.2 | 348.9 | −2.6% | −2.9% | −1.8% |
| HAP se_e2_a with se_e3 float32 tables, 88 × 5 (440) | narrow → narrow, sums | 425.2 | 422.2 | −0.7% | −1.5% | −1.5% * |
| HAP committee of four float32 tables, 88 (352) | wide, sums → narrow, sums | 311.6 | 301.1 | −3.4% | −4.1% | −2.7% |
| water se_e2_a float32 tables, 192 × 2 (384) | narrow → wide, sums | 277.1 | 269.4 | −2.8% | −2.5% | −2.6% |
| water se_e2_a float32 exact, 192 × 2 (384) | narrow → wide, sums | 394.1 | 385.0 | −2.3% | −1.6% | −2.1% |
| water se_e2_a float32 exact, 192 × 3 (576) | narrow → narrow, sums | 579.1 | 576.7 | −0.4% | −0.5% | −0.9% |
| water se_e2_a float64 tables, 192 × 2 (384) | narrow → narrow, sums | 1,133.7 | 1,133.4 | 0.0% | −0.2% | −0.5% |
| water se_e2_r float32 tables, 192 × 2 (384) | narrow, sums → wide, sums | 198.9 | 194.3 | −2.3% | −2.3% | −2.5% |
| water se_e2_r float32 tables, 192 × 5 (960) | narrow, sums → narrow | 516.6 | 507.6 | −1.7% | −0.5% | −1.9% |

\*: the two ways forced there differ in the sums of se_e3 as well, which
`--block-sums` sets for every descriptor; that case is left out of the
spans of the ways forced below.

Where the two choose differently, `change` spans −3.6% to +0.4% in the
second run (median −1.0%) and −4.1% to +0.3% in the first (median −1.3%);
the new build forced to each of the two ways, −4.7% to +0.2% and −3.8% to
+0.3%. Where they choose alike: −1.1% to +1.9% (median +0.1%) and −0.3% to
+3.6% (median +0.5%), against the build before against itself, −1.6% to
+1.4% and −2.0% to +3.2%. Of the four ways forced, the rule's was the
fastest in 51 of 60 cases in the second run and 48 in the first (the
hybrid apart, whose forced ways set the sums of se_e3 too), and otherwise
within 1.4% (1.5% in the first).

**What this leaves open.** Where the wide blocks have no room in shared
memory for their sums (large `sel` with the lookups: 1,000 slots of a net
of 16 outputs in float32), the rule takes the narrow blocks with the sums
before the wide ones without. For passes of fewer blocks than
multiprocessors that order is the wrong one for the HAP model: at 88 blocks
the wide blocks without the sums took 1.4% and 3.1% less than the narrow
ones with them (two runs), and at 176 and 224 they took 0.3% to 1.1% more.
No model in use has such a `sel`. Where only the narrow blocks without the
sums keep every block at once (the rule takes them), they were 0.6% to 4.1%
faster than the wide ones with the sums for single HAP models in float32
(528 to 968 centers) and 1.1% to 5.1% for the committee of four (676 and
896), between 0.6% slower and 1.8% faster for the HAP models in float64
(440 to 968), and about even for water (−1.5% to +1.3% from 576 to 960).
Past every way se_e2_a goes without the sums: 0.8% and 1.9% faster for
water at 1,536 centers, but 0.6% and 1.4% slower for HAP at 968.

**Tests.** `force_ways_by_the_blocks_kept_at_once` (a unit test of
`gpu_model.rs`) takes the rule through the edges of every way with what the
RTX 4090 keeps of the HAP models, with the overrides, without room for the
sums and past every way. On the device,
`the_two_body_force_kernels_take_the_ways_the_device_keeps_at_once`
(`native/tests/gpu_parity.rs`) checks what the driver reports (no more
blocks with the sums than without, fewer of the wide blocks than of the
narrow ones, with the sums as well where they have room) and, for se_e2_a
and se_e2_r exact in both precisions and with tables in float32, the way of
passes on both sides of what each way keeps, every way forced with the same
forces to rounding, the overrides one center either side of a pass, and
chunks; a committee whose models count as centers, for the rule and for the
width set; a model of 1,000 slots whose lookups leave the wide blocks no
room for their sums, of which what a multiprocessor keeps in every way is
held against its shared memory (`Device::shared_memory_per_multiprocessor`)
rather than against what the driver says; the limits of centers where the
driver does not say, with both overrides; and an se_e3 model, which reports
no two-body way. `the_sums_of_a_force_block_are_formed_either_way` now
expects of each pass what the rule makes of what the device reports, and of
a hybrid the way of its last two-body descriptor apart from the kernel
launched last. `the_multiprocessors_are_counted` (`gpu/tests/device.rs`)
counts them and their shared memory for a device and its sibling handle
(128 of 100 KB on a desktop RTX 4090).

**Mutations.** 46 mutants of the rule (`force_way`, `FORCE_WAYS`), of what
the driver is asked and for which kernel, of the wiring of a pass (its
blocks with the models of a committee, the overrides, the kernel launched,
the multiprocessors, the way reported), of the limits of centers where the
driver does not say, and of the count of multiprocessors and their shared
memory in the gpu crate: the tests above catch 45. The one left asks the
driver for blocks with more than 48 KB of shared memory, where it answers
no blocks without the opt-in that these kernels never take, so it changes
nothing. A review of the change (finders, then a check of each finding
against the code) found the tests tied to what an RTX 4090 keeps, the width
set for a committee and the sums set off past every way untested, and the
bench lines pairing the width of se_e2_a with the sums of se_e3 in a
hybrid; the tests above and `force_sums` (whether the last two-body pass
formed the sums, which the bench lines print beside `force_threads`) came
of it. A second review recomputed every number of this section and of the
docs from the record and checked the fixes, and another agent then tried to
refute each of its findings. All 17 held. Most were of wording (the water
model's slots, the registers in float32, one flag changing both halves of
the way, above); in the tests, a check of what the driver reports (fewer
narrow blocks with the sums than without) that a device with more shared
memory a multiprocessor than the RTX 4090 may fail, a check that held by
construction, and the two-body way of a hybrid untested. The bound by the
shared memory, the checks of the hybrids and of se_e3, and five of the
mutants came of it.

The GPU suites pass in release and debug on the code as committed (295
tests in 52 binaries with the GPU features); all 54 binaries of the
workspace pass without them (239 tests).

# The se_e2_a kernels look their tables up themselves, 2026-11-21

With tables in float32, three kernels around the embedding of se_e2_a took
most of a large evaluation. A kernel of the tables evaluated the quintic of
every output for every neighbor slot and stored its value and its slope,
200 numbers a slot with 100 outputs; the descriptor kernel read the values
back and the force kernel both. Under Nsight Systems the three took 1,428
of the 2,051 µs that the kernels of an evaluation of 5,632 HAP atoms took,
and 3,095 of 4,417 µs for 12,288 water atoms. Now, in float32, the descriptor
and force kernels look the values up in the tables themselves and the
kernel of the tables does not run; in float64 they read stored values as
before, which is cheaper there. Both ways give the same numbers but for the
order of their sums. An evaluation in float32 with tables is 5% to 8%
shorter for the HAP frames of 88 to 224 atoms, 37% for 5,632 atoms and 40%
for 12,288 water atoms.

**What a lookup costs.** A probe (`embedding_table_costs` in
`gpu/tests/costs.rs`, record
`embedding-table-costs-rtx4090-2026-11-21.json`) prices each step over a
million rows of 100 outputs, a warp a row as in the kernels, with tables of
178 pieces (the water model) and of 4,576 (a trained HAP model), the pieces
of the rows at random or in runs of 64 rows (ns a row, the range over the
tables and the runs):

| | look the value up | the value and its slope | write both, as the kernel of the tables | read one stored | read two |
|---|---:|---:|---:|---:|---:|
| float32 | 0.34–0.52 | 0.36–0.52 | 1.04–1.10 | 0.49 | 0.95 |
| float64 | 2.47–2.58 | 5.79–5.80 | 3.69–3.72 | 0.98 | 1.95 |

In float32 the stored values cost about 2.5 ns a row (written once, the
values read by the descriptor kernel and both by the force kernel) and the
lookups 0.7 to 1.0: a value costs no more to look up than to read, and its
slope comes almost free. In float64 the arithmetic outweighs the memory,
8.3 against 6.6.

**How.** The descriptor kernel finds the piece of the table and the place
in it for each neighbor slot of its atom once and keeps them in shared
memory, a place in the precision of the nets and a four-byte piece a slot;
it then evaluates the quintic of each output where it read the row before
(`cell_value`). The force kernel finds the piece, the place and the
derivative of the place for each slot in a first step, and evaluates the
value and the slope of each output in the second (`cell_value` and
`cell_tangent`). These are the functions the kernel of the tables uses
(`gpu/src/table.rs`), so the results differ only by the order in which they
add: over the 83 frames below the energies and virials came out bit for bit
and the forces within 8.4e-15 eV/Å, and in the largest frame the virial
within 1.4e-14 eV, no more than with both builds reading stored values. A
neighbor outside the tables raises the flag in the descriptor kernel, as it
did in the kernel of the tables, and the frame goes to the exact nets.
Where the blocks have no room in shared memory for what the lookups keep
(in float32 beyond 1,432 slots with nets of 100 outputs, 1,516 with 16),
the kernels read stored values; the chunks of a pass are sized for the
stored values either way. `GpuPotential::set_inline_tables` and
`--inline-tables on|off` choose the way whatever the precision, and the
`precision:` line of `omnimd-native-gpu-eval` says which a pass takes
(`embedding tabulated, looked up by the kernels`).

**Agreement** (the 83 sealed-test HAP frames with both trained se_e2_a
models, `hap-iter0-pre/ens4-f32-0` trained by omniMD and `hap/model-0` by
DeePMD-kit, tables from 0.5 Å, in float32 and float64; record
`inline-tables-agreement-rtx4090-2026-11-21.json`): looked up and stored,
the energies and virials are the same and the forces within 8.4e-15 eV/Å;
against the build before, which reads stored values, within 9.3e-15 eV/Å.
Against the exact nets both ways stand where the tables stood: in float32
1.6e-7 eV per atom and 9.1e-6 eV/Å with ens4-f32-0, 9.0e-8 and 7.9e-6 with
model-0; in float64 1.3e-13 and 8.8e-11.

**Evaluations of one frame** (`omnimd-native-gpu-eval --bench`, the build
before and this one alternated in five rounds, the build before twice a
round; least of each, µs; held to the performance cores; record
`inline-tables-eval-rtx4090-2026-11-21.json`, with the medians):

| frame | before | after | before again |
|---|---:|---:|---:|
| HAP 88 atoms, float32 with tables | 154.4 | 142.8 | 153.9 |
| HAP 169 atoms, float32 with tables | 185.4 | 175.4 | 185.3 |
| HAP 224 atoms, float32 with tables | 207.6 | 195.4 | 206.7 |
| HAP 704 atoms, float32 with tables | 511.8 | 417.1 | 509.7 |
| HAP 2,376 atoms, float32 with tables | 1,265.6 | 887.5 | 1,264.7 |
| HAP 5,632 atoms, float32 with tables | 2,413.1 | 1,520.2 | 2,411.5 |
| water 192 atoms, float32 with tables | 198.6 | 184.3 | 197.3 |
| water 1,536 atoms, float32 with tables | 932.8 | 675.0 | 932.3 |
| water 12,288 atoms, float32 with tables | 5,179.2 | 3,105.7 | 5,221.1 |
| HAP 88 atoms, float64 with tables | 403.7 | 406.9 | 404.3 |
| HAP 5,632 atoms, float64 with tables | 15,376.5 | 15,385.1 | 15,381.5 |
| water 1,536 atoms, float64 with tables | 4,588.1 | 4,594.4 | 4,582.2 |
| water 1,536 atoms, float64 | 8,471.7 | 8,468.9 | 8,456.2 |
| HAP 5,632 atoms, float32 with tables, held to stored values | 2,399.0 | 2,401.9 | 2,413.2 |
| HAP 88 atoms, float64 with tables, held to lookups | 403.9 | 413.1 | 405.3 |
| water 192 atoms, float64 with tables, held to lookups | 727.3 | 739.7 | 727.6 |
| HAP 5,632 atoms, float64 with tables, held to lookups | 15,379.4 | 15,173.6 | 15,380.4 |

The HAP frames are those of the engine benchmarks and the 88-atom one
replicated, with `hap-iter0-pre/ens4-f32-0`; the water frames with the
water model. Float32 with tables gains 5% to 8% up to 224 atoms, 18.5% at
704, 30% at 2,376 and 37% at 5,632; water 7% at 192, 28% at 1,536 and 40%
at 12,288. Float64, where the path is that of before, stays within 0.8%
(HAP 88 atoms with tables; medians 407.7 against 406.5 and 406.9), and so
does float32 held to stored values. Lookups in float64 made an evaluation
2.3% and 1.7% longer for 88 HAP atoms and 192 water atoms and 1.3% shorter for
5,632 HAP atoms, so float64 keeps the stored values.

Only times of one session are compared. In this one the build before took
longer than the grouped products had in their record that morning (154.4
against 138.5 µs for 88 atoms): run after the comparison, the build of the
grouped products before their review (a2c045f) and the build before
(0e57a4f) took the same, 152.9 and 150.7 µs for 88 HAP atoms, 203.4 and
204.7 for 224, 912.3 and 912.8 for 1,536 water atoms, and this change 139.7,
191.5 and 659.1 (in the record as `check_of_the_session`). The machine was
slower, not the review.

**The largest case**, the water frame of 98,304 atoms (record
`inline-tables-largest-rtx4090-2026-11-21.json`): float32 with tables took
40.9 ms an evaluation before and 24.6 after (`--bench 20` twice each, the
least). The energy is the same, the forces within 6.9e-18 eV/Å and the
virial within 1.4e-14 eV of 78; held to the stored values, within 6.1e-18
and 2.8e-14. With one pair 0.3 Å apart and tables from 2 Å, the frame
leaves the tables, both builds evaluate it with the exact nets, and the
energy is the same and the forces within 2.8e-17 eV/Å.

**Kernel by kernel** (Nsight Systems, µs an evaluation; record
`inline-tables-kernels-rtx4090-2026-11-21.json`):

| case | kernel of the tables | descriptor | forces | all kernels |
|---|---:|---:|---:|---:|
| HAP 88 atoms, before | 8.1 | 9.0 | 18.8 | 108.4 |
| HAP 88 atoms, after | | 12.4 | 18.6 | 103.0 |
| HAP 5,632 atoms, before | 512.0 | 318.6 | 597.8 | 2,051.0 |
| HAP 5,632 atoms, after | | 189.3 | 372.6 | 1,180.8 |
| water 12,288 atoms, before | 1,085.3 | 699.4 | 1,310.2 | 4,417.4 |
| water 12,288 atoms, after | | 260.4 | 774.3 | 2,319.3 |

With many atoms the descriptor kernel takes less time evaluating the
quintics than it took reading their values, and the force kernel less than
it took reading values and slopes. At 88 atoms the kernels take 5.4 µs less
and an evaluation 11.7 µs less; the rest is presumably the kernel of the
tables no longer issued and waited for, which was not measured apart. The
two builds ran one after the other, and kernels the change leaves as they
were moved between them: in water the grouped products of the fitting took
738.0 µs after against 773.8 and the environment kernel 138.0 against
122.7.

**The blocks of the force kernel.** Its limits (blocks of 256 threads up to
`WIDE_FORCE_CENTERS_F32`, 352 centers, and the sums of a block across its
warps up to `BLOCK_SUMS_CENTERS`, 352) were measured with stored values.
With the lookups, both changed alone and in pairs (record
`inline-tables-force-blocks-rtx4090-2026-11-21.json`, five rounds each,
least of each, µs; wide and narrow are 256 and 128 threads, across and by
warp where the sums of a block are formed):

| case (centers) | as it is | wide, across | narrow, across | wide, by warp | narrow, by warp | as it is again |
|---|---:|---:|---:|---:|---:|---:|
| HAP 2 × 88 (176) | 171.1 | 171.1 | 176.7 | 178.2 | 178.7 | 170.4 |
| water 192 (192) | 182.7 | 183.1 | 186.2 | 188.6 | 188.8 | 182.7 |
| HAP 224 (224) | 191.4 | 191.1 | 196.7 | 196.8 | 199.6 | 192.7 |
| HAP 3 × 88 (264) | 232.7 | 232.9 | 229.2 | 233.8 | 233.4 | 231.7 |
| HAP 2 × 169 (338) | 264.4 | 266.4 | 256.1 | 259.1 | 258.8 | 265.2 |
| HAP 4 × 88 (352) | 269.0 | 267.5 | 260.1 | 264.7 | 264.6 | 268.3 |
| HAP committee of four, 88 atoms (352) | 311.9 | 312.1 | 300.1 | 305.3 | 306.0 | 313.1 |
| water 2 × 192 (384) | 281.6 | 272.9 | 276.6 | 281.2 | 280.6 | 280.4 |
| HAP 6 × 88 (528) | 351.0 | 354.9 | 355.1 | 359.8 | 349.3 | 351.6 |

For HAP the sums across the warps keep their limit (at 528 centers each
warp's own sums are best), but the wide blocks do not: from 264 to 352
centers the narrow ones took 0.5% to 4.3% less (changed alone, 231.0
against 232.0 at 264, 260.5 against 268.1 at 352 and 298.7 against 312.2
for the committee). Two frames of water, 384 centers, past both limits,
took 3.1% less in wide blocks with the sums across the warps. No one number
of centers serves both models, so the limits stay.

Against the build before, with the limits as they are (the same cases and
the HAP frame of 704 and a committee of four on 224 atoms, the two builds
alternated in five rounds, the build before twice a round; least of each;
`before_and_after` in the same record), this change gains at every size:
least for the HAP batches from 264 to 352 centers, 2.0% to 2.6% (234.1
against 238.8 µs at 264, 268.6 against 275.5 at 352), where the narrower
blocks would take 0.5% to 4.3% more off; 5.4% to 7.3% from 88 to 224
centers; 8.8% for the committee of four on 88 atoms and 8.4% for two frames
of water (352 and 384); 13% to 20% from 528 to 896.

A count by hand (not measured) suggests why. A multiprocessor of the RTX
4090 (128 of them) has 100 KB of shared memory for its blocks, 1 KB of it
reserved for each block. A wide block of the HAP model with the lookups and
the sums across its warps keeps about 34.7 KB, so two fit, 256 blocks at
once; with the stored values three fit, 384. A block of the water model
fits three either way. A pass whose centers all fit at once gains from the
wide blocks, and one that takes a second wave of them loses: with the
lookups that puts HAP's limit between 224 and 264 centers and water's at
384, and with stored values HAP's at 384 in float32 and 256 in float64
(where two fit), near the measured 352 and 224. A rule by the blocks a pass
can keep at once (`cuOccupancyMaxActiveBlocksPerMultiprocessor` times the
multiprocessors) would replace the count of centers for the width of the
blocks, and may serve for the sums of a block as well.

**Tests.** A parity test
(`tables_looked_up_by_the_kernels_match_the_stored_values` in
`native/tests/gpu_parity.rs`) evaluates each case with the lookups and with
the stored values, holds them together within the tolerance of float64 in
both precisions, and checks which way each pass went: the default models;
nets of 40, 136 and 100 outputs, wider than a warp and than a block; odd
numbers of slots (41 and 80), where what the lookups keep ends off the
eight-byte grid on which the sums of the block follow; 1,500 slots of one
type with a narrow net; a committee of three in chunks of eleven atoms (the
last of four); a batch whose second frame leaves the tables, that one going
to the nets; a hybrid; a type without slots; atoms without neighbors and
atoms whose slots are all filled; and 2,000 slots in float32, where the
blocks have no room and the stored values are read. A unit test
(`shared_memory_of_the_lookups`) holds the shared memory of both kernels to
sizes worked out by hand; it runs in CI with the GPU feature, without a
card. Under compute-sanitizer the new test is clean in memcheck and
racecheck (in its default report, which showed nothing for a race
planted in a force kernel either: see 2026-11-23); initcheck reports 51
copies to the host of buffers that hold
bytes no kernel wrote (padding), and no kernel that reads such bytes.

The test of the stages of a profiled evaluation asked that the device's
time over them be at least half the host's time issuing them; it failed in
2 of the 30 runs of a round of mutations, at a third. Of 200 profiled
evaluations of 12 atoms, each in a process of its own, 8 had the device
below half, down to a quarter: 6 of 100 with the lookups and 2 of 100 with
stored values, so both paths do it (record
`profiled-device-share-rtx4090-2026-11-21.json`, with 25 runs of each way
on 12 and 88 atoms before them, where only 12 atoms with the lookups fell
below half, twice). The device now and then reaches the first mark late.
The test now asks it of the largest share of six evaluations.

Mutations of `native/src/gpu_model.rs`, in two rounds. Of 30 in the first
(the lookups of each slot, the layouts and sizes of the shared memory, the
choice of the way and what the embedding stage skips), 28 were caught; the
two that launched the kernels with no shared memory for the lookups by an
illegal address on the device, which took the other tests of the process
down with it (32 of 35 failed). Two shortened the shared memory of the
lookups by the four-byte pieces, in the descriptor kernel and in the force
kernel: the first was caught only by the test of the stages failing at
random, the second not at all. The unit test of the sizes came of it. All
nine of the second round were caught: those two, which now fail the unit
test and the parity tests, the launches of both kernels given no shared
memory for the lookups, the choice of the way where the review moved it,
the pass with the exact nets after a frame left the tables (two mutations),
and the eight-byte grid of the sums of a block in the kernel and on the
host; the last only by the unit test.

The GPU suites pass in release and debug on the code as committed (293
tests in 52 binaries with the GPU features); all 54 binaries of the
workspace pass without them (238 tests).

# The fitting nets of many rows in grouped cuBLAS products, 2026-11-21

Of a large evaluation in float32, the fitting nets were the stage that
took longest: 0.84 of 2.77 ms for the HAP frame of 88 atoms replicated to
5,632 (`--profile` on the build before). With that many rows they went
through cuBLAS a net at a time, some nineteen calls for each center type
and model, and the host issued those calls for 0.40 ms of the stage. A
batch of frames or a committee of models met the same cost sooner. Each
layer of all nets is now one grouped product (`cublas<t>gemmGroupedBatched`,
cuBLAS 12.5 and later), so `GroupedNetwork` (`gpu/src/grouped.rs`) takes six
products and five small kernels for three hidden layers, whatever the
number of nets. In float64 nothing changes: the fused kernel is taken at
every size there, as before, because the arithmetic of the double precision
units bounds both paths.

**The layout.** The products work on the rows of all nets at once, a group
a net, in the work buffers the set keeps between calls. After each forward
product one kernel adds the bias, applies the activation and the residual
and keeps the slope; the last one also applies the output layer, which has
one output: a warp a row sums the energy and writes the adjoint of the last
layer, so the backward pass starts without a product of its own. Going
back, a product a layer gives the adjoint of its input (added to the
adjoint of its output for a residual layer) and one kernel multiplies it by
the slopes of the layer below. A grouped product reads the addresses of its
operands from arrays on the device; they are uploaded again only when the
layout of a chunk changes, a copy of a few KB from pageable memory that the
host issues without waiting for the kernels before it (a probe of the
review, `upload_behind_a_busy_stream` in `gpu/tests/costs.rs`: 64 such
copies of 3 or 40 KB in a row behind a kernel of 4 ms did not wait, the
third of 512 KB did). On a cuBLAS older than 12.5, or for nets that do not
end in one linear output, the potential keeps the path a net at a time.

**Which path.** A grouped call takes the device 20 to 24 µs whatever its
size, so the grouped products cost some 0.2 ms more than the fused kernels
for few rows, and a net at a time costs some 0.13 to 0.14 ms more a net
than they do. By whole passes over batches in float32 with tables
(`--fused-fitting`, `--grouped-fitting`, least of three alternated runs,
µs):

| frames (atoms, models) | nets | rows | fused | grouped | a net at a time |
|---|---:|---:|---:|---:|---:|
| 1 (88, 1) | 4 | 88 | 140 | 344 | 619 |
| 8 (88, 1) | 4 | 704 | 480 | 498 | 770 |
| 10 (88, 1) | 4 | 880 | 591 | 558 | 861 |
| 16 (88, 1) | 4 | 1,408 | 968 | 834 | 1,064 |
| 32 (88, 1) | 4 | 2,816 | 1,941 | 1,358 | 1,613 |
| 4 (169, 1) | 5 | 676 | 469 | 491 | 895 |
| 6 (169, 1) | 5 | 1,014 | 692 | 649 | 1,028 |
| 16 (169, 1) | 5 | 2,704 | 1,831 | 1,278 | 1,660 |
| 1 (169, 4) | 20 | 676 | 490 | 529 | 2,947 |
| 2 (169, 4) | 20 | 1,352 | 879 | 751 | 3,273 |
| 4 (169, 4) | 20 | 2,704 | 1,724 | 1,157 | 3,646 |
| 16 (169, 4) | 20 | 10,816 | 9,253 | 3,699 | 5,979 |
| 4 (water 192, 1) | 2 | 768 | 516 | 524 | 499 |
| 8 (water 192, 1) | 2 | 1,536 | 1,071 | 896 | 876 |
| 10 (water 192, 1) | 2 | 1,920 | 1,347 | 1,043 | 1,042 |
| 12 (water 192, 1) | 2 | 2,304 | 1,635 | 1,179 | 1,205 |
| 24 (water 192, 1) | 2 | 4,608 | 3,101 | 2,015 | 2,103 |

The HAP frames are those of the engine benchmarks, with the HAP model
(`hap-iter0-pre/ens4-f32-*`), the water frames with the water model; the
records are in `fitting-paths-rtx4090-2026-11-21.json`.

The potential now goes by the rows of the fitting nets in a chunk, atoms
times models, and by the nets in it, center types times models: with three
nets or more it takes the fused kernels up to 800 rows and the grouped
products beyond; with one or two, the rule of before (the fused kernels up
to 340 atoms a type and model, then cuBLAS a net at a time) and the grouped
products from 1,920 rows. The rule of before had five-type models in the
fused kernels up to 1,700 atoms a model, whatever the number of models, and
a committee of four on 1,352 rows of HAP took 0.88 ms there against 0.75 in
grouped products.

**Evaluations of one frame** (`omnimd-native-gpu-eval --bench`, the build
before and this one alternated in five rounds, the build before twice a
round as a control; least of each, µs; held to the performance cores;
record `fitting-grouped-eval-rtx4090-2026-11-21.json`):

| frame | before | after | before again |
|---|---:|---:|---:|
| HAP 88 atoms, float32 with tables | 141.1 | 138.5 | 141.3 |
| HAP 224 atoms, float32 with tables | 193.2 | 192.7 | 192.1 |
| HAP 704 atoms, float32 with tables | 472.5 | 472.5 | 472.0 |
| HAP 2,376 atoms, float32 with tables | 1,436.3 | 1,168.3 | 1,429.5 |
| HAP 5,632 atoms, float32 with tables | 2,530.9 | 2,206.2 | 2,539.2 |
| water 1,536 atoms, float32 with tables | 862.5 | 867.5 | 866.3 |
| water 12,288 atoms, float32 with tables | 4,949.9 | 4,815.9 | 4,939.9 |
| HAP 224 atoms, float64 with tables | 694.1 | 693.8 | 696.0 |
| water 12,288 atoms, float64 | 60,403 | 60,516 | 60,513 |

The frames of up to 704 atoms and float64 take the paths of before and stay
within the control (the other cases of the record as well). A HAP frame of
2,376 atoms is 19% faster, one of 5,632 13% (325 µs of the 0.84 ms the
fitting nets took). Water has two nets: 1,536 atoms keep the nets one at a
time, as before; 12,288 take the grouped products and gain 2.7%. A first
build with the rule by rows alone had water of 1,536 atoms in the grouped
products and 30 µs slower (890.5 against 860.8 and 862.0), which is how the
nets came into the rule.

The largest case, the water frame of 98,304 atoms, after the review (the
build before against this one, one evaluation each compared, then
`--bench 20` twice each; record
`fitting-grouped-largest-rtx4090-2026-11-21.json`): no build ran out of
memory, and this one is within 1.9e-9 eV/Å of the build before in the
forces in float32 with tables (1.8e-4 eV of 5.1e6 in the energy, 2.2e-6 eV
of 78 in the virial), within 1.8e-9 eV/Å in float32 and within 8e-18 eV/Å
with the same energy in float64, the grouped products forced on or not.
Float32 with tables took 41.7 ms an evaluation before and 40.8 after,
float64 521.8 and 522.8 ms.

**Batches and committees** (`hap_batch.py` on each build, alternated in
three rounds, least of each; µs per pass, before → after, float32 with
tables; the three systems the script picks from `cases/hap`; record
`hap-batch-grouped-fitting-rtx4090-2026-11-21.csv`):

| system (atoms, types) | models | 1 frame | 2 | 4 | 8 | 16 | 32 | 64 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| lime (54, 2) | 1 | 130 → 129 | 149 → 146 | 188 → 189 | 308 → 310 | 580 → 579 | 960 → 957 | 1,634 → 1,598 |
| lime (54, 2) | 4 | 187 → 185 | 330 → 327 | 558 → 531 | 1,107 → 849 | 2,197 → 1,410 | 3,326 → 2,436 | 5,527 → 4,740 |
| HAP(001) + CO2 (91, 5) | 1 | 140 → 140 | 174 → 175 | 263 → 264 | 476 → 477 | 940 → 799 | 1,687 → 1,256 | 2,630 → 2,095 |
| HAP(001) + CO2 (91, 5) | 4 | 346 → 347 | 492 → 494 | 902 → 738 | 1,762 → 1,143 | 4,823 → 1,904 | 6,015 → 3,634 | 9,253 → 6,904 |
| monetite (224, 4) | 1 | 194 → 193 | 330 → 331 | 612 → 579 | 1,280 → 1,001 | 1,904 → 1,632 | 3,150 → 2,801 | 5,851 → 5,472 |
| monetite (224, 4) | 4 | 602 → 602 | 1,204 → 930 | 2,308 → 1,481 | 4,502 → 2,564 | 6,645 → 4,943 | 11,143 → 9,623 | 21,345 → 19,549 |

- A committee of four gains most: 1.2 to 1.8 times from 1,400 to 7,200
  rows (HAP(001) + CO2, 8 frames: 1.76 against 1.14 ms; monetite, 8
  frames: 4.50 against 2.56 ms). The 4.82 ms of 16 frames of 91 atoms before
  (2.53 times) is the fused kernel well past where it pays.
- One model gains 1.06 to 1.34 times from 16 frames of 91 atoms and 4 frames
  of 224 on, and nothing below, where the fused kernels stay.
- Lime has two types: one model keeps the paths of before (3,456 rows at 64
  frames take the grouped products and gain 2%); four models make eight
  nets and gain like the others.
- The committee of the four models over the 83 frames of the case in
  batches of 16 (`hap_batch.py --check`, this build), each member against
  DeePMD: float32 within 4.1e-7 eV per atom and 9.0e-6 eV/Å, float32 with
  tables 3.3e-7 and 1.2e-5, float64 1.8e-13 and 5.6e-13, float64 with
  tables 1.8e-13 and 7.8e-11. The build before, checked the same way in
  this session: float32 3.6e-7 and 8.3e-6, with tables 3.6e-7 and 6.6e-6,
  float64 as now. The float32 products add in another order, and the
  committee of 16 frames took the fused kernels before.

**Model deviation through the engine** (`hap_deviation.py`, the four
models over the 83 frames, time per frame from a run over them once and
one over them 25 times; record
`hap-deviation-grouped-fitting-rtx4090-2026-11-21.json`): float32 with
tables 0.219 ms per frame before and 0.114 after, and in a second run in the
other order 0.325 and 0.213; the time per frame is the difference of two
whole processes and varies that much from run to run, so the gain is 1.5
to 1.9 times. Float64 is unchanged (2.323 and 2.327). The deviations of the
two builds differ by up to 1.6e-6 eV/Å in float32 (3.2e-15 in float64) and
stay within 2.4e-6 of those from DeePMD's forces.

**Replicas in MD** (`hap_replicas.py` on each build, alternated in two
rounds, least of each: NVT at 300 K, 0.5 fs, float32 with tables; µs per
step and replica, before → after; record
`hap-replicas-grouped-fitting-rtx4090-2026-11-21.csv`):

| system (atoms) | one run | 8 replicas | 16 | 32 |
|---|---:|---:|---:|---:|
| HAP bulk (88) | 147.3 → 148.0 | 64.4 → 64.4 | 64.2 → 56.2 | 54.9 → 46.3 |
| HAP(001) + water + CO2 (169) | 183.3 → 181.6 | 123.2 → 106.7 | 114.0 → 86.9 | 88.9 → 73.6 |
| monetite (224) | 202.7 → 202.2 | 167.6 → 132.6 | 127.6 → 110.0 | 107.4 → 96.3 |

A single run keeps its path. Replicas gain 1.12 to 1.31 times where their
rows pass 800 (eight replicas of 88 atoms are 704 rows and stay in the
fused kernels).

**Tests.** A device test (`grouped_network_matches_cpu_value_and_gradient`)
holds the grouped products to the CPU networks in float64 (1e-12) and
float32 (1e-4), value and gradient: five fitting nets with residual layers
and timesteps, nets whose width changes after a layer without residual, nets
of one hidden layer, and nets wider than a warp has lanes; calls of
different sizes one after another, each twice, so that the work buffers and
the arrays of addresses are used again; groups that are refused (among
them more than the 65,535 a call takes, the limit of the grid), and six
shapes of nets that are. Seven mutations of `grouped.rs` were each caught by
it: the arrays of addresses not uploaded again, the residual of the
gradient not added, the adjoint of the output layer not written, the
residual dropped in the forward kernel or in that of the last layer, the
nets left out of the group table, the weights of the first net used for
all. An eighth, two buffers for the adjoints that no longer alternate,
survived because one buffer serves: the products read the adjoints of the
activation inputs only, never those of the layer outputs; the second buffer
is gone. The limit of groups lifted is caught by the message of the refusal:
without the limit the launch of the kernels fails as well, so a test that
asked for an error alone, as the first one did, passed. The parity tests of
the potential (`native/tests/gpu_parity.rs`) now compare the grouped
products and the nets one at a time with the CPU reference, for single
frames, a float32 model, batches and a committee, and a potential held to
the grouped products serves frames of three sizes in turn, so that the
layout of its chunks changes between evaluations; on a cuBLAS before 12.5
they compare the path a net at a time twice. The rule that picks the path
is a function of its own (`FittingRule::path` in
`native/src/gpu_model.rs`), and unit tests of its bounds run in CI with the
GPU feature, without a card. The GPU suites pass in release and debug on
the code as committed (291 tests in 52 binaries with the GPU features); all
54 binaries of the workspace pass without them.

# The neighbor search input packed in one pass, 2026-11-20

The request was to speed up the host's packing of the neighbor search
input, which for thousands of atoms took longer than the search kernel
(next section: 154 µs for 5,632 atoms against the kernel's 108). The
packing now places every atom once, into memory the search keeps between
calls, and writes the four-byte entries of the input straight into the
words it uploads. The input is the same, bit for bit. On a performance core
it takes 43% to 48% less time from 88 to 12,288 atoms; a search with its
packing and a wait for the device is 4.8 µs shorter for 88 atoms and 44.7
for 5,632; an evaluation in float32 with tables is 4 to 5.5 µs shorter for
the HAP frames of 169 and 224 atoms and 47.5 for 5,632 (1.7% to 2.6%), and
an MD step of 169 atoms 5.6 (of 224 atoms 2.5 to 5.8, by which run of the
build before). An upload from pinned memory was priced as well and left
out.

**What the packing did.** Every call allocated the order of the atoms by
system, a copy of the positions of each system, the fractional and wrapped
positions and the cells of its atoms (`bin`), a cursor array for the
counting sort and a vector of the four-byte entries, which it then paired
into words (15 µs of 107 for 5,632 atoms in a first probe). The floor of
each fractional coordinate, three an atom, was a call into the C library:
the x86-64 baseline of the gnu target has no rounding instruction.

**What it does now.** `plan` groups the atoms by system and lays out the
grid of each (`Shape`: cells, stencil reach, and how an atom is placed).
`fill` places each atom once, writes what goes in atom order (its wrapped
position and its cell), counts the atoms of each cell, and then writes what
goes in cell order by a counting sort. The entries go through a view of the
words as 32-bit halves, in the order in which the old packing paired them.
The order, the grids, the cell of each atom and the counts stay with the
search (`Scratch`), and the words are zeroed only when their count
changes: every word is written, the half past the last entry included. On a
processor with SSE4.1, `fill` runs a copy compiled with it, where the floor
is one instruction.

**Tests.** The packing it replaced stays for the tests only
(`gpu/src/nlist/reference.rs`). A test packs more than 400 inputs both
ways: faces, corners and points far outside a skewed cell, signed zeros and
subnormals, an axis so thin that the stencil reaches past the packed
images, a sparse box whose grid is coarsened, atoms that coincide in an
open cell, three systems with their atoms interleaved, the errors (a system
without atoms, a singular cell), and 400 random inputs of one to three
systems in skewed cells of 3 to 40 Å or open ones, at scales up to 10⁴ Å.
It checks the same words from both paths of `fill` and from `pack`, over
stale words and scratch, for inputs whose entries fill the last word and
for some that leave half of it. Eight mutations of the single pass were
each caught by it: a header entry, the pad or the terminator left stale, a
fraction of exactly 1 kept, the atoms of a cell reversed, the magnitude of
an open system skipped, the counts of the system before kept, the cell
starts not offset. The GPU suites, which hold the lists to brute force,
pass as before (237, 93, 195, 195 and 93 tests).

**The host's time.** A probe in the unit tests (not committed) packs the
HAP frames of the engine benchmarks, the 88-atom one replicated 2 and 4
times along each axis, and the water frames, periodic, cutoff 6 Å; it
first checks that the single pass gives the words of the old packing on
every frame, periodic and open. Each variant is timed over seven batches
of 0.1 s and the least batch kept, in the order old, single pass, portable
path, portable again, single pass again, old again; the process held to
one performance core of the i9-14900K, three runs (µs a pack, the least;
`neighbor-search-packing-i9-14900k-2026-11-20.json`):

| frame | atoms | old | single pass | its portable path | single pass / old |
|---|---:|---:|---:|---:|---:|
| HAP | 88 | 1.82 | 1.04 | 1.17 | 0.57 |
| HAP | 169 | 3.45 | 1.84 | 2.10 | 0.53 |
| HAP | 224 | 4.36 | 2.41 | 2.68 | 0.55 |
| HAP | 704 | 14.17 | 7.35 | 8.66 | 0.52 |
| HAP | 5,632 | 114.64 | 60.59 | 69.01 | 0.53 |
| water | 192 | 3.73 | 2.08 | 2.29 | 0.56 |
| water | 1,536 | 28.84 | 14.93 | 17.03 | 0.52 |
| water | 12,288 | 232.08 | 124.37 | 135.87 | 0.54 |

The copy compiled with SSE4.1 takes 8% to 15% less time than the portable
path. On an efficiency core everything takes 1.5 to 2 times as long; there
the single pass is 51% to 55% shorter than the old packing and the SSE4.1
copy 15% to 24% shorter than the portable path. Runs left to the scheduler
moved between the two kinds of core: in one build the single pass came out
slower than its portable path in all three such runs, which held to one
core it never was. The before and after timings below hold every process
to the performance cores but the first (logical processors 2 to 15).

**The search's own costs.** `neighbor_search_costs` (tests/costs.rs) runs
a search 3,000 times back to back after 100 to warm up (`issue`: the
host's pace) and 3,000 times with a wait for the device after each (`with
a sync`: packing, upload, kernel and the wait), for 88 atoms of four types
at the density of hydroxyapatite and the same replicated to 704 and 5,632,
cutoff 6 Å. The test of 868614f and of this change, the one before twice a
round, seven rounds, the least (µs a search;
`neighbor-search-costs-packing-rtx4090-2026-11-20.json`, with the medians):

| atoms | issue: before | after | before again | with a sync: before | after | before again |
|---:|---:|---:|---:|---:|---:|---:|
| 88 | 15.4 | 13.8 | 13.3 | 25.3 | 20.5 | 25.8 |
| 704 | 21.2 | 42.5 | 22.3 | 49.0 | 41.2 | 48.7 |
| 5,632 | 175.9 | 176.2 | 175.8 | 281.9 | 237.2 | 282.0 |

With a wait after each search, the single pass saves about what it saves
on the host for 704 and 5,632 atoms (7.8 and 44.7 µs against 6.8 and 54),
and for 88 atoms more (4.8 against 0.8; why was not measured). Issued back
to back, the search of 704 atoms takes twice as long as before, about as
long as with a wait: the host now reaches the next upload while the kernel
still runs (its packing, 7.4 µs, is shorter than the kernel, 19), and the
times fit an upload of 40 KB from pageable memory that then waits for the
stream: the driver API's notes on synchronization behavior say that when
pageable memory must first be staged to pinned memory, the driver may
synchronize with the stream. (Erratum, 2026-11-21: a probe did not
reproduce that wait. Behind a kernel of 4 ms, 64 copies of 40 KB from
pageable memory, one after another, each returned within 9 µs; of copies of
512 KB the third waited. What the searches issued back to back wait for is
open; `upload_behind_a_busy_stream` in `gpu/tests/costs.rs`.) Before, the
packing (14
µs) and the calls kept the host behind the kernel. Evaluations, MD steps
and the trainer wait for their results before the next search, so they do
not issue searches that way.

**Before and after.** The evaluator of 868614f and of this change, the one
before twice a round, five rounds, the least (µs an evaluation;
`hap-eval-packing-rtx4090-2026-11-20.json`, with the medians):

| case | before | after | before again | after − before |
|---|---:|---:|---:|---:|
| HAP 88, float32 with tables | 150.7 | 151.7 | 150.7 | +1.0 |
| HAP 169, float32 with tables | 185.6 | 181.4 | 185.9 | -4.2 |
| HAP 224, float32 with tables | 208.5 | 203.0 | 207.8 | -5.5 |
| HAP 88, float64 with tables | 399.8 | 399.6 | 400.3 | -0.3 |
| HAP 169, float64 with tables | 709.6 | 704.4 | 708.1 | -5.2 |
| HAP 224, float64 with tables | 743.7 | 740.1 | 742.1 | -3.6 |
| HAP 704, float32 with tables | 516.7 | 507.0 | 517.1 | -9.7 |
| HAP 5,632, float32 with tables | 2,784.8 | 2,737.3 | 2,772.4 | -47.5 |
| water 192, float64 | 1,234.8 | 1,230.3 | 1,236.8 | -4.5 |
| water 1,536, float64 | 8,426.5 | 8,404.2 | 8,412.2 | -22.3 |
| water 12,288, float64 | 65,895.6 | 65,780.7 | 65,955.8 | -114.8 |

The build before differed from itself by 0 to 1.6 µs on the HAP frames up
to 704 atoms, and the frames of 169 to 704 atoms gained 3.6 to 9.7 (the
medians agree: 4.5, 5.8 and 8.7 in float32). For 5,632 atoms the gain,
47.5 µs (45.6 by the medians), is about what the packing saves and four
times what the build before differed from itself (12.4). For 88 atoms and
for the water frames the differences are about those of the control (for
12,288 water atoms 114.8 against 60.2, and 67.4 against 70.3 by the medians).

The engine (`omnimd-mlmd run`: NVT, CSVR at 300 K, 20,000 steps of 0.5 fs)
of 868614f and of this change, with the evaluator beside it, five rounds,
the least (µs; `hap-md-step-packing-rtx4090-2026-11-20.json`):

| frame | step: before | after | before again | evaluation: before | after | before again |
|---|---:|---:|---:|---:|---:|---:|
| 88 atoms | 157.8 | 156.4 | 156.7 | 151.2 | 150.3 | 149.3 |
| 169 atoms | 206.4 | 200.8 | 207.9 | 185.4 | 182.4 | 185.3 |
| 224 atoms | 219.9 | 214.1 | 216.6 | 209.0 | 204.0 | 208.8 |

A step of 169 atoms is 5.6 µs shorter (the build before differed from
itself by 1.5); one of 224 atoms is 5.8 shorter than the first run of the
build before and 2.5 than its second, which differed from the first by
3.3; one of 88 atoms is within the control.

**Pinned memory.** The search uploads its input from the pageable vector
it packs into. A probe build of 868614f (engine and evaluator, not
committed) instead copied the input into a pinned (page-locked, cached)
staging buffer of the search, waited on an event of its last upload before
writing it again, and uploaded from there; a switch in the environment
chose the path, the pageable one twice a round, five rounds, processes left
to the scheduler (µs, the least;
`hap-search-pinned-upload-rtx4090-2026-11-20.json`, with the medians):

| case | pageable | pinned | pageable again |
|---|---:|---:|---:|
| evaluation HAP 88 | 155.5 | 162.6 | 153.6 |
| evaluation HAP 169 | 186.4 | 192.4 | 187.6 |
| evaluation HAP 224 | 211.2 | 215.5 | 210.4 |
| evaluation HAP 5,632 | 2,809.8 | 2,805.5 | 2,795.0 |
| evaluation water 1,536 | 8,450.8 | 8,454.3 | 8,459.0 |
| evaluation water 12,288 | 66,164.5 | 66,213.5 | 66,209.7 |
| MD step HAP 88 | 164.0 | 172.4 | 165.7 |
| MD step HAP 169 | 227.4 | 233.0 | 219.8 |
| MD step HAP 224 | 229.8 | 240.4 | 232.4 |

The evaluations of the HAP frames took 4.3 to 7.1 µs longer from pinned
memory while the pageable path differed from itself by up to 1.9 (by the
medians 4.6 to 6.1 longer, against up to 2.6), and the
MD steps 5.6 to 10.6 longer, with the pageable path up to 7.6 from itself
(169 atoms). For thousands of atoms the differences were about those of
the control. In a loop of its own, the upload of the input of 169 atoms
with a wait for it had taken 10.6 µs from pinned memory and 22.8 from
pageable memory; in an evaluation that difference does not show, and the
path through the staging buffer costs more than it saves. Not built.

# The neighbor search with four warps a center, and a skin priced, 2026-11-20

The request was to keep the neighbor list across MD steps with a Verlet
skin. Before building one, this section priced it: how many steps a list
with a skin lasts in MD of the HAP frames, and what a step that measures the
stored candidates again, instead of scanning the stencil, would save. The
scan was most of the search kernel, because one warp walked the whole
stencil of its center. With a block of four warps a center the scan is
short, and for the HAP frames a skin would then save at most about 3 to 4.5
µs of an evaluation of 150 to 210 µs, and about nothing with a skin wide
enough to last. The four warps are in; the skin is not built for these
sizes. For thousands of atoms the host's packing of the search input is
the larger part (below).

**How long a list with a skin lasts.** NVT molecular dynamics (CSVR, τ 50
fs, 0.5 fs steps, 2,000 steps) of the three HAP frames of the engine
benchmarks with the trained se_e2_a model in float32 with tables, at 300 and
500 K, by the engine of 475cafb. From each build of the list, the steps
until the two atoms that have moved most since then have together moved
more than the skin (the cell is fixed); steps per build, the first build
counted (`hap-skin-intervals-rtx4090-2026-11-20.json`):

| frame | K | largest step of an atom (Å) | skin 0.5 Å | skin 1 Å | skin 2 Å |
|---|---:|---:|---:|---:|---:|
| 88 atoms | 300 | 0.029 | 23.5 | 125.0 | 2000 |
| 88 atoms | 500 | 0.040 | 17.7 | 58.8 | 2000 |
| 169 atoms | 300 | 0.037 | 11.9 | 27.4 | 111 |
| 169 atoms | 500 | 0.052 | 9.6 | 21.3 | 59 |
| 224 atoms | 300 | 0.035 | 12.0 | 69.0 | 2000 |
| 224 atoms | 500 | 0.046 | 9.4 | 27.8 | 2000 |

**Where the time of the search kernel goes.** A probe build stops the
kernel after each of its steps; marks around 3,000 launches back to back
(500 for 5,632 atoms) after 20 to warm up, so a launch that returns at once
takes the host's pace. Cutoff 6 Å, sel [44, 16, 60, 72, 20]; 704 and 5,632
atoms are the 88-atom frame replicated 2 and 4 times along each axis (µs a
launch; the stops scatter by a microsecond or two, so a later stop can read
less than an earlier one; `hap-search-stages-rtx4090-2026-11-20.json`):

| atoms | warps | launch and return | through the scan | through exact distances | all | candidates a center |
|---:|---:|---:|---:|---:|---:|---:|
| 88 | 1 | 5.3 | 14.8 | 17.2 | 19.7 | 74 |
| 88 | 2 | 4.8 | 11.2 | 13.1 | 14.5 | 74 |
| 88 | 4 | 4.7 | 8.0 | 9.4 | 12.8 | 74 |
| 88 | 8 | 8.7 | 9.2 | 8.6 | 12.2 | 74 |
| 169 | 1 | 5.4 | 13.6 | 14.9 | 18.6 | 71 |
| 169 | 2 | 7.1 | 10.7 | 12.7 | 14.3 | 71 |
| 169 | 4 | 6.5 | 10.1 | 9.1 | 12.3 | 71 |
| 169 | 8 | 5.4 | 8.4 | 10.9 | 12.7 | 71 |
| 224 | 1 | 5.6 | 15.8 | 14.7 | 19.1 | 78 |
| 224 | 2 | 6.9 | 10.2 | 12.2 | 14.7 | 78 |
| 224 | 4 | 6.7 | 9.4 | 9.1 | 13.2 | 78 |
| 224 | 8 | 6.4 | 8.3 | 8.8 | 13.2 | 78 |
| 704 | 1 | 6.9 | 15.2 | 19.7 | 25.8 | 74 |
| 704 | 2 | 5.0 | 12.5 | 15.5 | 21.7 | 74 |
| 704 | 4 | 5.0 | 12.6 | 14.3 | 19.4 | 74 |
| 704 | 8 | 6.3 | 13.1 | 18.7 | 25.7 | 74 |
| 5,632 | 1 | 7.0 | 50.8 | 73.8 | 114.5 | 74 |
| 5,632 | 2 | 7.4 | 35.8 | 61.9 | 104.5 | 74 |
| 5,632 | 4 | 8.1 | 42.8 | 74.1 | 107.8 | 74 |
| 5,632 | 8 | 7.5 | 67.8 | 111.4 | 143.1 | 74 |

With one warp a center, the scan was about 9.5 of the 19.7 µs for 88 atoms:
the warp walks the 27 cells of the stencil, 9 columns of 3, one after the
other, and a center waits for every step of it. With four warps the
columns go to the warps in turns (3, 2, 2 and 2 of them) and the scan takes
about 3.3 µs. For 5,632 atoms the blocks already fill the device, and the
double precision pass and the ranking take most of the kernel. The kernel
in four warps: every warp appends its batches of 32 atoms to the one buffer
of candidates of the block through a count in shared memory (an atomic add
a batch), the double precision pass and the ranking take the candidates 128
at a time, and the nearest distance and the status bits of a center come
from the warps through shared memory and two barriers that also reduce. A
slot follows from the ranks alone, so the order in which the warps fill the
buffer does not matter: in this probe 2, 3, 4, 8, 9 and 16 warps gave the
list of one warp, bit for bit, on all five frames.

**What a skin would save.** On the same probe, the candidates stored by a
search with a scan radius of rcut + s are what the refresh of a list with a
skin of s reads back; the refresh moves each image by the shifts of its two
atoms, measures the candidates in double precision and ranks them as a
search does. Four warps a center (µs a launch, and the host's packing of
the input of a search, binning included):

| atoms | fresh search to rcut | read back: rcut | rcut + 1 Å | rcut + 2 Å | candidates: rcut | + 1 Å | + 2 Å | host packing |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 88 | 12.8 | 8.3 | 11.9 | 13.4 | 74 | 119 | 177 | 1.7 |
| 169 | 12.3 | 9.4 | 13.1 | 14.9 | 71 | 112 | 163 | 3.5 |
| 224 | 13.2 | 10.4 | 14.3 | 15.3 | 78 | 124 | 187 | 5.9 |
| 704 | 19.4 | 15.7 | 18.6 | 28.6 | 74 | 119 | 177 | 16.2 |
| 5,632 | 107.8 | 82.5 | 100.4 | 157.9 | 74 | 119 | 177 | 153.9 |

A skin of zero is the bound: about 3 to 4.5 µs a step for the frames of the
runs (one pass of the probe, whose stops scatter by a microsecond or two). A
skin that lasts (1 Å: 21 to 125 steps) reads back 112 to 124 candidates
where a search keeps 71 to 78, and that takes 11.9 to 14.3 µs against 12.3
to 13.2 for a fresh search, within the scatter of the probe. A skin would
also spare most of the host's packing, 1.7 to 5.9 µs at these sizes (a
refresh still needs the positions on the device). Thousands of atoms are
another case: for 5,632 atoms a 1 Å skin reads back in 100.4 µs against
107.8 for a fresh search, and the packing is 154 µs here (125 to 167 over
the runs of the probe), more than the kernel. There a skin, or a faster
packing, could save about 5% of an evaluation of 2,770 µs: the host part of
the search is what to look at for large systems.

**Warps per center.** A probe evaluator whose search takes its warps per
center from the environment, and the ranking loop unrolled by 4 or 8
(`WARPS:UNROLL`). The HAP frames with the trained se_e2_a model in float32
with tables, the 88-atom frame replicated, and the water frames with the
water model in float64; the least of five rounds, the order of the
configurations reversed every other round (µs an evaluation;
`hap-search-warps-rtx4090-2026-11-20.json`, with the medians):

| case | 1 | 2 | 4 | 8 | 4:4 | 2:4 | 4:8 |
|---|---:|---:|---:|---:|---:|---:|---:|
| HAP 88 | 156.0 | 149.7 | 149.3 | 147.4 | 150.9 | 150.3 | 150.3 |
| HAP 169 | 193.2 | 187.0 | 185.1 | 185.3 | 184.6 | 186.7 | 185.9 |
| HAP 224 | 215.7 | 210.3 | 209.3 | 208.5 | 207.9 | 211.8 | 209.1 |
| HAP 704 | 527.1 | 522.2 | 518.0 | 523.8 | 516.3 | 517.3 | 516.8 |
| HAP 5632 | 2776.2 | 2763.0 | 2768.4 | 2778.7 | 2778.8 | 2762.0 | 2762.8 |
| water 192 f64 | 1255.9 | 1239.5 | 1232.6 | 1236.9 | 1238.7 | 1242.7 | 1238.5 |
| water 1536 f64 | 8435.3 | 8462.7 | 8440.8 | 8445.7 | 8431.9 | 8449.4 | 8440.4 |

Four warps were the fastest or within the scatter of the fastest
throughout; eight were within the scatter of four up to 224 atoms and for
the water frames, slower from 704 HAP atoms on, and cost the kernel a third
more for 5,632 atoms. Unrolling the ranking loop changed nothing beyond the
scatter, and is not done.

**Before and after.** The evaluator of 475cafb and of this change, the one
before twice a round (`before again`: what the machine adds), five rounds,
the least of each (µs an evaluation; `hap-eval-search-warps-rtx4090-2026-11-20.json`,
with the medians):

| case | before | after | before again | after − before |
|---|---:|---:|---:|---:|
| HAP 88, float32 with tables | 155.0 | 149.8 | 157.4 | -5.3 |
| HAP 169, float32 with tables | 192.6 | 188.2 | 193.3 | -4.5 |
| HAP 224, float32 with tables | 217.4 | 210.2 | 216.1 | -7.3 |
| HAP 88, float64 with tables | 411.8 | 407.4 | 413.3 | -4.4 |
| HAP 169, float64 with tables | 720.3 | 715.5 | 720.1 | -4.7 |
| HAP 224, float64 with tables | 748.6 | 749.1 | 752.4 | +0.5 |
| HAP 704, float32 with tables | 524.8 | 521.4 | 525.9 | -3.4 |
| HAP 5,632, float32 with tables | 2,797.8 | 2,810.9 | 2,784.2 | +13.1 |
| water 192, float64 | 1,259.9 | 1,243.1 | 1,258.7 | -16.8 |
| water 1,536, float64 | 8,482.0 | 8,494.6 | 8,490.0 | +12.6 |
| water 12,288, float64 | 66,071.3 | 66,165.2 | 66,112.5 | +93.9 |

From 1,536 atoms on the differences are a fraction of a percent either way.
For 5,632 HAP atoms and 1,536 water atoms they are about what `before again`
differs from `before` (+13.1 against 13.6 µs, +12.6 against 8.0; the
medians: 2,836 → 2,819 µs and 8,500 → 8,499). For 12,288 water atoms the build
after was 93.9 µs (0.14%) slower, more than the 41.2 by which the build
before differed from itself, and 27.9 slower by the medians (66,175 →
66,202). Nine more rounds of the two water frames later (`water_rerun` in
the record; every time about 8% below those of the first run, which is why
builds are compared within a run only) gave 7,818.2, 7,814.3 and 7,807.1 µs
for 1,536 water atoms (before, after, before again) and 60,592.6, 60,757.0 and
60,730.6 for 12,288, where the build before differed from itself by 138.0
(by the medians 60,868, 60,898 and 60,876). The probe evaluator, one build
with one, two and four warps, nine rounds on 12,288 water atoms and no
configuration run twice: 60,635.5, 60,667.7 and 60,676.9 µs (medians
60,785, 60,891 and 60,863; `water_12288` in
`hap-search-warps-rtx4090-2026-11-20.json`), each spread over 280 to 300 µs
from its least to its most. So by the least four warps came out slowest in
all three runs at 12,288 water atoms, but by how much is not established: 26 to
164 µs depending on the run and the reference (0.04% to 0.27%), against
runs of the build before that differed by 41 and 138. The 224-atom frame in
float64 reads 757.1 → 750.6 µs by the medians. The same two builds again later in the
session, nine rounds on the HAP cases only, gave less for 88 atoms (µs;
`second_run` in the record):

| case | before | after | before again | after − before |
|---|---:|---:|---:|---:|
| HAP 88, float32 with tables | 152.5 | 150.3 | 152.5 | -2.3 |
| HAP 169, float32 with tables | 189.7 | 186.1 | 190.8 | -3.7 |
| HAP 224, float32 with tables | 213.8 | 208.9 | 214.2 | -4.9 |
| HAP 88, float64 with tables | 403.9 | 400.1 | 407.9 | -3.8 |
| HAP 704, float32 with tables | 522.6 | 517.2 | 522.8 | -5.4 |
| HAP 5,632, float32 with tables | 2,769.3 | 2,766.6 | 2,770.9 | -2.7 |

So an evaluation of 88 to 704 atoms is 2 to 7 µs shorter, less than the 7
µs the kernel lost for 88 atoms; why the evaluation keeps less of it was
not measured.

The engine: NVT molecular dynamics (CSVR, 300 K, τ 50 fs) of the three
frames, 20,000 steps of 0.5 fs, the same model in float32 with tables, the
engines of 475cafb and of this change alternated in five rounds, the least
of each, beside evaluations of the same frames by the two evaluators (µs;
`hap-md-step-search-warps-rtx4090-2026-11-20.json`):

| frame | per | before | after | before again |
|---|---|---:|---:|---:|
| 88 atoms | step | 170.5 | 165.8 | 170.4 |
| 88 atoms | evaluation | 155.6 | 154.7 | 154.6 |
| 169 atoms | step | 241.7 | 232.2 | 222.9 |
| 169 atoms | evaluation | 193.2 | 188.7 | 193.2 |
| 224 atoms | step | 239.4 | 234.3 | 238.3 |
| 224 atoms | evaluation | 214.4 | 209.4 | 217.4 |
| 169 atoms, again in seven rounds | step | 243.8 | 221.7 | 239.8 |
| 169 atoms, again in seven rounds | evaluation | 191.5 | 187.0 | 192.7 |
| 88 atoms, again in seven rounds | step | 162.2 | 159.8 | 163.4 |
| 88 atoms, again in seven rounds | evaluation | 152.2 | 150.2 | 152.7 |

A step of 88 atoms is 2.4 to 4.7 µs shorter and one of 224 atoms 5.1. The
step of the 169-atom frame sits near 222 or near 240 µs from run to run with
either build (the build before: 241.7 and 222.9 in the first run), so its
steps are not compared here; why it has two levels was not looked into. The
evaluations of 88 atoms beside the steps of the first run differed by
nothing, those of the rerun by 2 µs.

**Tests and mutants.** `every_count_of_warps_gives_the_list_of_one`
(`gpu/tests/device.rs`) searches seven frames (cubic, skewed, narrower than
the cutoff, 392 cells, truncated, open, and open with a buffer of seven so
that some centers take the serial path) with 1, 2, 3, 4, 5, 8 and 16 warps,
and asks for the list of one warp bit for bit; then systems searched
together with a tight selection, coincident pairs among centers whose
candidates take more than one warp, and the status of every center; then
forty atom types, more than a warp has lanes, of which only the last eight,
counted by other warps, are truncated. A unit test bounds the shared memory
of a block at its largest buffer for 1 to 16 warps and 1 to 40 types. Of 14
mutants of the kernel and its launch (the columns dealt by four whatever the
warps, the coincident bit or the truncation bit or the nearest distance from
warp 0 only, no broadcast of a batch's place, no barrier before the count of
candidates, the double precision pass a warp's own, counts not atomic, a
block for several centers, warps clamped to 32 or from 0, shared memory
without the warps' minima, the capacity bound for one warp), all 14 fail a
test; the truncation bit from warp 0 only failed none until the case of forty
types was added.

# The sums of the force kernels, and what the fitting nets wait for, 2026-11-20

The section below left the device's time over an evaluation of the 88-atom
frame by stage: the fitting nets 62 of 158 µs, the search 28, the forces 25.
This one takes the fitting nets and the force kernel apart, kernel by kernel
and step by step. The fitting nets gave nothing worth changing, and what was
tried there is here with its numbers. The force kernels did work in double
precision for one lane of a warp in two places, which is gone, and the sums
of their blocks had a fault that no model in use can meet, which is mended.
The engine's step was timed beside an evaluation of the same frame, and the
trainer, which shares the force kernels, beside the build before.

**A kernel taken apart in place.** A probe build gives a kernel one more
argument, the number of its steps after which it returns, and launches it
four more times with that argument before its own launch. The results of the
pass stay what they are, the kernels after it read what they read otherwise,
and the time added is four times the kernel's up to that step, with the
device behind the host as in any pass. (A stop fixed at compile time would
not do: the compiler drops the loops whose results nothing reads.) The least
of five or seven rounds; a step is the difference of two stops, and one
under a microsecond is within what the rounds scatter.

**The fitting nets.** 1,600 inputs, three hidden layers of 240 and an
output, in float32: three kernels a pass, the first hidden layer forward in
tiles, the other layers forward and backward with two rows a block, the
first layer backward in tiles. By the rows of a pass (the HAP frames of 54,
88, 169 and 224 atoms; the nets alone, 400 passes one after the other, µs):

| step | 54 rows | 88 rows | 169 rows | 224 rows |
|---|---:|---:|---:|---:|
| first layer forward, in tiles: launched and returning at once | 2.2 | 2.5 | 2.4 | 2.0 |
| its weights and inputs to shared memory | 2.0 | 2.7 | 4.0 | 4.2 |
| its sums | 3.7 | 6.3 | 10.1 | 13.3 |
| the other layers, two rows a block: launched and returning at once | 2.4 | 2.4 | 1.9 | 1.9 |
| the first layer from its partial sums | 4.4 | 4.5 | 4.7 | 4.8 |
| second hidden layer forward | 5.8 | 5.8 | 6.1 | 7.2 |
| third hidden layer forward | 5.5 | 5.5 | 5.9 | 6.7 |
| output layer and seeds | 0.6 | 0.7 | 0.7 | 0.8 |
| third hidden layer backward | 5.1 | 5.0 | 5.4 | 6.3 |
| second hidden layer backward, and the end of the kernel | 5.2 | 5.4 | 5.2 | 5.8 |
| first layer backward, in tiles: launched and returning at once | 2.4 | 2.6 | 2.8 | 2.5 |
| its weights and adjoints to shared memory | 3.5 | 5.8 | 8.6 | 10.0 |
| its sums | 8.2 | 10.5 | 19.4 | 25.1 |
| the three kernels | 51.0 | 59.7 | 77.3 | 90.7 |
| a pass of the nets | 49.4 | 57.8 | 77.9 | 90.5 |

- The kernel of the other layers takes 29 to 34 µs whatever the rows. Its
  block reads the weights of the second and third hidden layers once going
  forward and once going backward, 230 KB each time, at 5 to 7 µs a time.
- The two kernels of the first layer grow with the rows: 22 µs for 54 rows
  and 57 for 224, 45% of the pass and 63%.
- Launching the three kernels is 6 to 8 µs of a pass: 2 to 3 µs for each, as
  long as a kernel that returns at once takes.

Three things were tried there on probe builds, and none was taken, each
being worth less than 3 µs of an evaluation of 150:

- The sums of the middle kernel split among two, three or four sets of
  threads in a block (512 to 1,024 threads), each set a share of the inputs
  of every neuron, the shares added up through shared memory. With two sets
  a pass of 54 rows took 47.8 µs where it takes 49.9, one of 88 rows 56.3
  where it takes 58.3, and one of 224 rows 91.8 where it takes 91.0; three
  and four sets were no better than two, and a hidden layer still took 5 µs
  with a quarter of the reads to a thread. (The same code with one set took
  1.2 to 1.9 µs longer than the kernel as it is.)
- Four rows a warp in the forward tile kernel instead of two, so that a
  weight read from shared memory serves four products: the kernel went from
  11.6 to 9.8 µs at 88 rows, from 16.5 to 15.3 at 169 and from 19.7 to 17.2
  at 224, and stayed at 8.1 to 8.2 at 54; a pass of 88 rows from 58.3 to
  56.7 µs and one of 224 from 90.8 to 88.7. With chunks of 64 rows instead
  of 32 the kernel took 15.9 µs at 224 rows but 12.9 at 88.
- Loads of 16 bytes a lane, for a quarter of the load instructions over the
  same weights: a warp alone took 35 ns for such a load where one of 4 bytes
  takes 11.5, so 8.8 ns a weight instead of 11.5 (a probe of `load_costs` in
  `gpu/tests/costs.rs`; its modes were not kept). The first layer copies its
  weights in 2 to 10 µs a kernel, so less than a quarter of that was to be
  had.

**The force kernel of se_e2_a.** In place in an evaluation in float32,
before → after the two changes below (probe builds, µs):

| step | 88 atoms | 169 atoms | 224 atoms |
|---|---:|---:|---:|
| launched and returning at once | 2.0 → 2.1 | 2.2 → 2.5 | 2.3 → 2.4 |
| B of the atom to shared memory, and its adjoint | 2.0 → 3.1 | 2.4 → 2.1 | 2.8 → 2.0 |
| the sums of the slots, a warp a slot | 13.4 → 9.6 | 16.5 → 14.0 | 16.5 → 13.4 |
| the Jacobians and the forces on the neighbors, a thread a slot | 1.4 → 2.5 | 3.4 → 2.9 | 2.9 → 4.8 |
| the sums of the block | 4.3 → 1.5 | 7.9 → 2.6 | 8.8 → 2.3 |
| the kernel | 23.2 → 18.7 | 32.4 → 24.1 | 33.3 → 24.9 |

- *The sums of the slots.* A warp sums dE/d(env row) of one neighbor slot
  over the outputs of the embedding in the precision of the networks. Its
  first lane then turned the five sums into double and scaled them: eleven
  instructions in double precision a slot for one lane's numbers, and an
  instruction in double precision takes the multiprocessor as long with one
  lane at work as with thirty-two. The five sums now go to shared memory as
  they are, and the thread that has the slot in the next step, where every
  lane has one, turns them into double with the same operations; that step
  took up to 2 µs more for it. The force kernel of se_e2_r did the same with
  one sum a slot.
- *The sums of a block.* Every thread holds what its slots gave to the force
  on the block's atom and to the nine entries of its virial, in double.
  Every warp reduced its twelve over its lanes, five additions each with
  half the lanes at work, then a quarter, and so on: sixty additions in
  double precision a warp, 480 for a block of eight warps. The threads now
  put down what they hold in shared memory (twelve doubles a thread), and a
  warp for each sum adds up the warps lane by lane and reduces its lanes
  once: 156 additions for a block of eight warps. This is in the force
  kernels of all three descriptors, for the passes named below.

What is left of the slots' step, 10 to 14 µs, was not taken apart further.

**A fault in the sums of a block, mended.** With these changes the trainer,
which still has every warp reduce its own sums, no longer agreed with the
potential on one of its tests: a frame whose first atom has 260 neighbors,
under se_e3, whose force kernel has blocks of 256 threads and so gives four
of them two neighbors each. Against the CPU reference the sums across the
warps were right and those of every warp alone were not: the force on that
atom was 4e-9 to 1.5e-8 eV/Å off for 257, 260 and 300 neighbors, the virial
about 1e-8 eV, in every run alike, and the forces of the frame added up to
that much instead of to nothing, so what the block gave its neighbors was
right and its own sums were not. A barrier of the block before the warps
reduce their sums sets it right; the sums across the warps have one where
the threads have put theirs down. The cause was not found: a barrier of the
warp in that place set it right for one model and not for another, and a
barrier of the block between the reductions and the atomics that add them up
did not. The force kernels of se_e2_a and se_e2_r summed rightly without a
barrier in the three cases tried (shells of 130, 137 and 200 neighbors,
blocks of 128 and 256 threads), and the float64 forces of the HAP models,
whose 212 slots are more than a block of 128 has threads, are within 7.8e-11
eV/Å of DeePMD-kit's on the 83 frames of the sealed test (with tables, the
section of 2026-11-18). No model on disk has an se_e3 descriptor with more
than 138 slots, so none could give a thread of that kernel two neighbors.
Every force kernel now has the barrier, the trainer's too.

**Which passes take the sums across the warps.** The room for them is twelve
doubles a thread, 12 KB for a block of 128 threads and 24 KB for one of 256,
beside what a block had. One build with every warp reducing its own in every
pass against the sums across the warps in every pass that has room for them
(`--block-sums 0` and `--block-sums 1000000`), the widths of the blocks as
they are below, alternated in five rounds, the least of each: what the sums
across the warps add to a whole evaluation or take off it, by the centers of
the pass (its atoms times its models):

| centers | the pass | se_e2_a, float32 | se_e2_r, float32 | se_e3, float32 | se_e2_a, float64 | se_e2_r, float64 | se_e3, float64 |
|---:|---|---:|---:|---:|---:|---:|---:|
| 54 | a frame of 54 atoms | −1.9% | −2.0% |  | −1.0% | −1.2% |  |
| 88 | a frame of 88 atoms | −1.8% | −1.8% | −2.7% | −0.9% | −1.7% | +3.1% |
| 108 | two frames of 54 | −1.8% | −1.4% |  | −0.6% | −1.7% |  |
| 162 | three frames of 54 | −3.6% | −3.1% |  | −0.9% | −1.7% |  |
| 169 | a frame of 169 atoms | −3.7% | −4.1% | −2.1% | −0.8% | −3.1% | −1.3% |
| 176 | two frames of 88 | −3.2% | −3.3% | −2.2% | −1.1% | −1.9% | −1.1% |
| 192 | water, a frame of 192 atoms | −2.6% | −4.0% | −1.0% | −1.4% | −1.8% | −1.5% |
| 216 | four frames of 54 | −2.9% | −3.3% |  | −0.6% | −2.1% |  |
| 224 | a frame of 224 atoms | −2.5% | −3.4% | −2.7% | −0.8% | −1.6% | −1.4% |
| 264 | three frames of 88 | −3.7% | −4.0% | −3.2% | −0.3% | −0.7% | −1.3% |
| 270 | five frames of 54 | −2.7% | −3.6% |  | −0.2% | −1.0% |  |
| 352 | four frames of 88 | −3.1% | −4.7% | −2.5% | −0.6% | −0.6% | −1.7% |
| 352 | four models, a frame of 88 atoms | −2.2% |  |  | −0.6% |  |  |
| 528 | six frames of 88 | +3.7% | −2.4% | −3.9% | +2.8% | −0.8% | −1.2% |
| 896 | four models, a frame of 224 atoms | +2.2% |  |  | 0.0% |  |  |
| 1,536 | water, a frame of 1,536 atoms | +0.5% | −3.2% | −2.8% | −1.0% | −0.1% | −0.7% |
| 12,288 | water, a frame of 12,288 atoms | +0.1% | 0.0% |  | 0.0% | −0.2% |  |

A setting against itself is 0.3% apart in the middle and 1.3% at most (5 of
94 cases over 1%). With an se_e3 descriptor beside the se_e2_a one, at 88,
169 and 224 atoms: −1.7%, −3.8%, −3.6% in float32 and −0.5%, −2.3%, −0.9% in
float64.

In float32 the sums across the warps take 1.0% to 4.7% off every evaluation
of up to 352 centers, whatever the descriptor. Past that the descriptors
part: with se_e2_a an evaluation of 528 centers takes 3.7% longer and a
committee of 896 2.2% (at 1,536 and 12,288 within 0.5%), with se_e2_r or
se_e3 one of 528 or 1,536 centers 2.4% to 3.9% shorter. In float64 the gain
is smaller: 0.2% to 1.4% with se_e2_a up to 352 centers and 2.8% more at
528, 0.6% to 3.1% with se_e2_r up to 528, and 0.7% to 1.7% with se_e3 from
169 centers on. At 88 centers an evaluation with se_e3 in float64 took 3.1%
longer with them, and 1.4% as a batch of one frame. So a pass with an
se_e2_a descriptor forms the sums across the warps up to 352 centers
(`native::gpu_model::BLOCK_SUMS_CENTERS`), passes with se_e2_r and se_e3 at
any size, and every pass only where its block has room within 48 KB
(`set_block_sums_centers` and the evaluator's `--block-sums` move the limit
for every descriptor; `block_sums_shared` says which way a pass took).
Nothing was measured between 352 and 528 centers, so the limit lies
somewhere in between.

**The widths of the blocks again.** The limits of the wider blocks of the
two-body force kernels (the section below) were found while every warp
reduced its own sums, which a block of eight warps did twice as much of as
one of four. With the sums as they are now, blocks of 128 threads for every
pass against blocks of 256 for every pass, in five rounds:

| centers | the pass | se_e2_a, float32 | se_e2_r, float32 | se_e2_a, float64 | se_e2_r, float64 |
|---:|---|---:|---:|---:|---:|
| 54 | a frame of 54 atoms | −4.9% | −5.6% | −0.9% | −4.2% |
| 88 | a frame of 88 atoms | −5.0% | −5.0% | −0.7% | −4.4% |
| 108 | two frames of 54 | −4.3% | −4.3% | −0.7% | −3.5% |
| 162 | three frames of 54 | −1.7% | −4.9% | −0.3% | −2.5% |
| 169 | a frame of 169 atoms | −3.2% | −4.5% | −0.3% | −2.7% |
| 176 | two frames of 88 | −2.6% | −4.4% | −1.1% | −1.6% |
| 192 | water, a frame of 192 atoms | −2.7% | −4.2% | −0.1% | −2.1% |
| 216 | four frames of 54 | −1.2% | −3.6% | +0.5% | −2.5% |
| 224 | a frame of 224 atoms | −3.1% | −4.2% | −0.2% | −1.8% |
| 264 | three frames of 88 | −1.3% | −3.9% | −1.0% | −0.5% |
| 270 | five frames of 54 | −2.8% | −3.9% | +0.2% | +0.2% |
| 352 | four frames of 88 | −2.0% | −2.2% | −0.3% | −0.8% |
| 352 | four models, a frame of 88 atoms | −2.1% |  | +4.0% |  |
| 528 | six frames of 88 | +2.9% | +1.6% | −0.7% | +1.7% |
| 896 | four models, a frame of 224 atoms | +2.9% |  | −1.5% |  |
| 1,536 | water, a frame of 1,536 atoms | −0.4% | +1.2% | +0.5% | +0.6% |
| 12,288 | water, a frame of 12,288 atoms | +2.8% | +3.2% | +0.6% | +0.1% |

A setting against itself is 0.3% apart in the middle and 2.3% at most (9 of
74 cases over 1%). With an se_e3 descriptor beside the se_e2_a one, at 88,
169 and 224 atoms: −4.0%, −1.8%, −2.4% in float32 and −0.7%, +0.2%, +0.9% in
float64.

In float32 the wider blocks take 4% to 6% off an evaluation at 54 to 108
centers and 1.2% to 5% from 162 to 352, where the gain had ended at 224; at
528, 896 and 12,288 centers they add 1.6% to 3.2%, at 1,536 they are within
1.2%. In float64 they take 1.6% to 4.4% off an evaluation with se_e2_r up to
224 centers (up to 108 before), less than 1% at 264 to 352, and add 1.7% at
528; one with se_e2_a stays within 1.7% at every size but one, a committee
of 352 centers, 4.0% longer. The wider blocks therefore go to float32 passes
of up to 352 centers and float64 passes of up to 224
(`WIDE_FORCE_CENTERS_F32` and `WIDE_FORCE_CENTERS_F64`, 224 and 108 before).
Both limits of 352 come from the same grid of passes, with nothing between
352 and 528. This comparison was run before the barrier of the section
above: in its se_e2_a passes of more than 352 centers every warp reduced its
own sums without it, in both widths.

**Measured.** The build before (a798b12) and this one with `--compress 0.5`,
alternated in seven rounds in one session, the least of each kept, before →
after. Trained HAP models on frames of the sealed test, microseconds for
energy, forces and virial (`--bench 3000`):

| frame | precision | se_e2_a to 6 Å | se_e2_r to 6 Å | se_e3 to 4 Å | se_e2_a to 6 Å with se_e3 to 4 Å |
|---|---|---:|---:|---:|---:|
| 88 atoms | float32 | 150 → 145 | 113 → 111 | 128 → 127 | 212 → 205 |
| 88 atoms | float64 | 382 → 378 | 181 → 179 | 207 → 208 | 498 → 494 |
| 169 atoms | float32 | 185 → 177 | 142 → 136 | 163 → 158 | 270 → 253 |
| 169 atoms | float64 | 678 → 669 | 281 → 271 | 320 → 315 | 835 → 824 |
| 224 atoms | float32 | 208 → 200 | 165 → 158 | 188 → 183 | 290 → 276 |
| 224 atoms | float64 | 709 → 701 | 309 → 301 | 368 → 365 | 893 → 883 |

Other passes:

| pass | centers | float32 | float64 |
|---|---:|---:|---:|
| four se_e2_a models, a frame of 88 atoms | 352 | 346 → 334 | 1,042 → 1,028 |
| four se_e2_a models, a frame of 224 atoms | 896 | 612 → 611 | 2,602 → 2,578 |
| se_e2_a, one frame of 88 atoms | 88 | 151 → 146 | 383 → 379 |
| se_e2_a, two frames of 88 atoms | 176 | 187 → 178 | 674 → 664 |
| se_e2_a, three frames of 88 atoms | 264 | 240 → 228 | 986 → 975 |
| se_e2_a, four frames of 88 atoms | 352 | 277 → 266 | 1,043 → 1,026 |
| se_e2_a, six frames of 88 atoms | 528 | 398 → 394 | 1,623 → 1,608 |
| se_e3, one frame of 88 atoms | 88 | 127 → 128 | 206 → 207 |
| se_e3, two frames of 88 atoms | 176 | 166 → 161 | 324 → 320 |
| se_e3, three frames of 88 atoms | 264 | 202 → 193 | 463 → 455 |
| se_e3, four frames of 88 atoms | 352 | 212 → 203 | 491 → 482 |
| se_e3, six frames of 88 atoms | 528 | 312 → 294 | 732 → 721 |
| se_e2_a, water, a frame of 192 atoms | 192 | 212 → 205 | 704 → 697 |
| se_e2_a, water, a frame of 1,536 atoms | 1,536 | 891 → 883 | 4,279 → 4,243 |
| se_e2_a, water, a frame of 12,288 atoms | 12,288 | 5,115 → 5,005 | 32,516 → 32,261 |
| se_e2_r, water, a frame of 192 atoms | 192 | 172 → 167 | 315 → 305 |
| se_e2_r, water, a frame of 1,536 atoms | 1,536 | 733 → 714 | 1,802 → 1,777 |
| se_e2_r, water, a frame of 12,288 atoms | 12,288 | 3,929 → 3,863 | 13,218 → 13,103 |
| se_e3, water, a frame of 192 atoms | 192 | 419 → 413 | 1,075 → 1,071 |
| se_e3, water, a frame of 1,536 atoms | 1,536 | 2,201 → 2,164 | 6,275 → 6,253 |

The build before against itself: 0.21% apart in the middle and 0.97% at
most, none of the 64 cases over 1%. In float32 the passes are 3.4% shorter
in the middle and up to 6.4%; the pipeline's path, se_e2_a with tables, went
from 150 to 145 µs at 88 atoms (3.3%), from 185 to 177 at 169 (4.7%) and
from 208 to 200 at 224 (3.9%). se_e3 on the 88-atom frame came out 1.2%
shorter alone and 0.6% longer as a batch of one, where the build before
differed from itself by 1.0% and 0.3% there: no change that this run can
tell. In float64 the passes are 1.1% shorter in the middle and up to 3.3%,
and se_e3 at 88 atoms came out 0.9% longer alone, where the build before
differed from itself by 0.6% (0.1% longer as a batch of one); the sums
across the warps cost it 1.4% to 3.1% there in the comparison of the two
ways (above). Past the limits a pass keeps the sums of the slots, the
barrier and, with se_e2_r or se_e3, the sums across the warps: a committee
of 896 centers in float32 is 0.1% shorter, six frames of 88 atoms with
se_e2_a 1.1%, the water frames of 1,536 and 12,288 atoms 0.9% to 2.5% in
float32 and 0.3% to 1.4% in float64. The build after with the limits of the
build before (`--block-sums 0`, `--wide-forces 224` in float32 and `108` in
float64; the third column of the record) has the sums of the slots in the
precision of the networks and the barrier as its only differences: it took
1.0% off a float32 evaluation in the middle (from 1.0% longer, with se_e2_r
at 88 atoms, to 2.0% shorter) and 0.3% off a float64 one (from 0.7% longer
to 1.4% shorter). Most of the gain is the sums across the warps and the
wider blocks up to the new limits. No frame left its tables.

**The engine's step.** `omnimd-mlmd run` with the trained se_e2_a model of
the evaluator's benchmarks in float32 with tables (`compress_min_distance`
0.5): NVT (CSVR, 300 K, τ 50 fs) of a frame of the sealed test, 20,000 steps
of 0.5 fs, a sample every 50 steps; the engine prints the time of its steps,
model loading not included. The engine of a61ca3e (the evaluation code of
a798b12) and this one, alternated in five rounds with the two evaluators
beside them on the same frames and model (`--bench 3000`), the least of
each, µs:

| frame | a step | an evaluation |
|---|---:|---:|
| 88 atoms | 161.0 → 157.4 | 152.5 → 146.6 |
| 169 atoms | 216.2 → 199.2 | 186.7 → 178.5 |
| 224 atoms | 222.6 → 217.4 | 210.6 → 200.9 |

The engine before against itself came out 0.4% to 1.1% apart, the evaluator
0.2% to 0.6%. At 88 and 224 atoms a step took 8 to 17 µs more than an
evaluation of its frame (the integrator, the thermostat, the samples), and
the steps gained 3.6 and 5.2 µs where the evaluations gained 5.9 and 9.7. At
169 atoms a step took 30 µs more than an evaluation before and 21 after, so
the step went 17 µs shorter where the evaluation went 8 µs shorter; that was
not looked into.

**The trainer.** omnimd-native-gpu-train launches the same force kernels: it
has the sums of the slots in the precision of the networks and the barrier,
and every warp still reduces its own sums. 10,000 steps of the first-pass
dataset of HAP iteration 0 (171 frames of 54 to 224 atoms, a frame a step)
in float32, the two builds alternated in three rounds, the best rate of
each: with the se_e2_a pipeline model 588.1 → 594.4 steps a second (1.1%
more, where the build before differed from itself by 0.3%), with an se_e3
model to 4 Å 1,405.5 → 1,406.0 (the same; 0.1%). The losses at the end of a
run differ from run to run within either build (the forces are added up by
atomics in no fixed order), so they say nothing of the change.

**Host memory that kernels read and write.** An evaluation uploads a few
kilobytes before its first kernel and copies a few back after its last. A
probe (not kept) had a kernel read its input from host memory that is pinned
and mapped to the device, and write its output there, with about 30 µs of
device work between as in an evaluation: a cycle of 8 KB each way took 51.7
µs with the two copies, 51.7 with the input read from host memory, 49.2 with
the output written to it and a wait for the stream, 46.4 with both; with 32
KB each way 55.9, 58.4, 50.8 and 52.4. (With no work between, 22.3 against
11.1 µs.) The force kernels add to their results with atomics, which such
memory is not for, so the results would need a kernel of their own to carry
them over: not done.

**What this costs.**

- A float64 se_e2_a model needs 40 bytes of shared memory a neighbor slot in
  the force kernel where it needed 32: at an embedding width of 100 the
  check at load refuses one from 1,067 slots, where it did from 1,334. No
  model on disk is refused for it (all 150 files checked in float64 with
  both builds; three of them are empty and refused by both). A float32 model
  needs 20 bytes a slot where it needed 32.
- The sums across the warps take 12 or 24 KB of shared memory a block more,
  which costs a pass with many blocks: with se_e2_a they add 2.8% to 3.7% at
  528 centers, and so stop at 352, a limit measured on one card with nothing
  measured between 352 and 528.
- se_e3 in float64 at 88 centers: 1.4% to 3.1% longer with the sums across
  the warps, which it takes at every size.
- The barrier is in every force kernel, also where every warp reduces its
  own sums: se_e2_a passes past 352 centers, blocks without room, the
  trainer. The third column of the record (`after_by_warp`) and the
  trainer's runs above are what it costs.
- The forces and the virial of a pass formed either way differ by the
  rounding of a block's sums, which are added in another order.

**Not done.** The levers of the fitting nets above, each under 3 µs; the 10
to 14 µs of the slots' step; the cause of the fault; a lower limit for se_e3
in float64; host memory mapped to the device; a check in every kernel that
its shared memory fits the size it is launched with, which would find what
memcheck does not (below).

**Tests** (on this machine; the GPU suites do not run in CI).
`the_sums_of_a_force_block_are_formed_either_way`
(`native/tests/gpu_parity.rs`) has every descriptor, a hybrid of three and
one that ends with se_e2_a (whose force kernel then adds to the virial of
the first), in both precisions, by both ways and with both widths, at the
limit of centers and one past it, as a potential starts and with one number
for all, for batches (also in chunks of a frame's atoms, which count a
chunk's centers) and a committee, a pass of one center with a limit of none
and of one, and a model whose 600 slots leave room for the sums of a block
of 128 threads and not for those of one of 256; each against the CPU
reference or with the same energies and forces within 1e-11.
`an_atom_with_more_neighbors_than_a_force_block_has_threads` has frames like
the one that showed the fault, for all three descriptors, by both ways and
both widths, against the CPU reference.
`few_centers_take_wider_blocks_in_the_two_body_force_kernels` has the new
limits. The trainer's test of an se_e3 atom with more neighbors than a
kernel has threads passes again.
`the_stages_of_an_evaluation_are_timed_by_the_device` bounds the device's
time of an evaluation by the time of the call, which waits for the last
mark, where it bounded it by the host's issuing: the last mark can reach the
device a while after the host issued it, and that bound failed now and then
in the mutation rounds under mutants that do not reach the test (once 0.88
ms on the device against 0.37 of issuing).

**Mutation rounds.** 63 mutants of this change (the kernels, the launches
and the trainer), each against the GPU parity tests or the trainer's: 56
were caught at once. Three more were caught once the test above had a pass
in chunks, a pass of one center and a hybrid ending with se_e2_a: a pass in
chunks counted by all its atoms, a limit of none read as one, and an se_e2_a
force kernel that forms its sums across the warps whenever it adds to the
virial, room or not (it wrote up to 24 KB past its block's shared memory,
and the device stopped on an illegal address). One gives the same forces and
no test can tell it: a launch that makes room for the sums and leaves the
kernel reducing warp by warp. Three were not caught by the tests: the
se_e2_a force kernel given 96 bytes of shared memory too few, and the
se_e2_r one given too little by its dE/dD, in the potential and in the
trainer. compute-sanitizer's memcheck over the force kernels' tests finds
the second, where the shortfall is 1,088 bytes (an embedding of 136 in
float64; 306 errors), and neither the third (at most 320 bytes in the
trainer's tests) nor the 96 bytes of se_e2_a: on this card it reported
accesses from 1,024 bytes past the size a block is launched with on, and
none before. Over the same tests of this change it finds no error. The first
round had counted three of these as caught by the old bound of the stages
test, which failed now and then under mutants that cannot reach it; run
twice again with the new bound, they came out as told here. The 50 mutants
of the earlier rounds on the wider blocks and the clock of the stages that
touch this code were run again, and all were caught. The 34 of the clock,
which only the stages test catches, were run once more with the new bound
and caught again: 33 by checks that the code as it is meets exactly (a stage
with no time, host times that do not add up to the call, means that are not
the means, times that are missing) and one by a device time of less than
half the issuing (in 20 runs of 20, at 0.30 to 0.41 of it); none by the
bound by the call.

Locally: the workspace 234 tests, the engine with `native-gpu` 93, the GPU
crates 192, each in release and debug; `cargo fmt --check` clean; the legacy
`cuda` features compile.

Files: `hap-eval-force-sums-rtx4090-2026-11-20.json` (before and after;
and `-r1`, a first run of five rounds an hour and a half earlier, every case
in it 8% to 14% longer for a reason not found, the cases bound by the device
too, and what the change takes off alike: 3.3% and 1.2% in the middle),
`hap-eval-block-sums-rtx4090-2026-11-19.json` (the two ways of the sums),
`hap-eval-force-blocks-rtx4090-2026-11-19-r2.json` (the two widths, with the
sums as they are now), `hap-md-step-rtx4090-2026-11-20.json` (the engine's
step) and `hap-train-force-sums-rtx4090-2026-11-20.json` (the trainer). The
probe builds and their outputs are not in the repository.

# Where an evaluation of a small frame goes, 2026-11-19

The pipeline's models evaluate frames of 54 to 224 atoms, and an evaluation
of one of them is a dozen device calls. The cost model of the device crate
said that twenty avoidable calls are a third of such a step, and the
sections below removed calls one after the other. This one set out to find
which calls of the production path (se_e2_a with tables, float32) are still
avoidable. It found none: the calls are not what such an evaluation waits
for. What it does wait for is named here stage by stage. Two things in it
are shorter now; what else was tried is listed with its numbers.

**Where the host is.** On a probe build of the code as it was (46a2f20) that
read the host's clock after the calls of every stage and waited for nothing,
an evaluation of the 88-atom frame took 166 µs: the host issued all its
calls in 40 µs (sorting the atoms 2, the neighbor search with its packing
and upload 13, the environment 6, the tables 3, the descriptor 3, the
fitting nets 9, the forces 3) and then waited 120 µs in the copy back. Two
rearrangements that have the host issue a kernel sooner left the evaluation
within 2 µs of where it was: the search issued before the results are
cleared instead of after, and the results copied back to pinned memory.

**Stage times by the device.** `--profile` waited for the device after every
stage, which times an evaluation that never runs otherwise: the device
stands still after every stage while the host issues the next. It now issues
a mark into the device's stream after the calls of each stage
(`omnimd_gpu::Device::mark`, a CUDA event) and reads the marks when the
results are back. `stages_ms.device` is the device's time between marks,
`stages_ms.issue` the host's time to issue the calls of each stage and its
mark, `wall` the whole. The 88-atom frame in float32 with tables, after the
two changes below (means of 3,000 evaluations, µs):

| | neighbors | environment | embedding | descriptor | fitting | forces | download | all |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `issue` | 21.7 | 10.2 | 7.0 | 13.6 | 25.2 | 8.0 | 87.0 | 172.8 |
| `device` | 28.3 | 7.0 | 13.0 | 13.0 | 66.6 | 25.5 | 13.2 | 166.6 |
| the device with one stage marked (a probe build) | 27.7 | 5.7 | 10.7 | 11.2 | 62.3 | 25.1 | 15.4 | 158.0 |

The marks are not free, and in a pass this short they show. One costs the
host 4.5 to 5 µs to issue on an idle device and the device 1.5
(`device_times_by_marks` in `gpu/tests/costs.rs`). With eight of them the
host issued for 86 µs before the copy back, where the probe build of the
paragraph above issued in 40, and the evaluation took 180 µs where it takes
151. The last row is the check: a probe build that issues two marks an
evaluation, at the two ends of one stage, run seven times with a stage each.
Those evaluations took 156 to 166 µs, and against them the stages of
`--profile` are 1.3, 2.2, 1.8 and 4.3 µs longer for the environment, the
embedding, the descriptor and the fitting nets, within a microsecond for the
search and the forces, and 2 µs shorter for the copy back. For the same
frame in float64 (388 µs) and the 224-atom frame in float32 (208 µs) the two
ways agree within a microsecond for every stage. So in this session
`--profile` was right to a microsecond a stage for those two passes of 208
and 388 µs, and put up to 5 µs too many on a stage of the shortest.

What the marks add goes by the pace of the host, and that is not the same
from one session to the next on this machine. The profile of an earlier
build of this change read 167 µs for the 88-atom frame on 2026-11-18; the
same binary read 178 and 188 today, beside 179 to 186 for the final one.
`device_times_by_marks` gave 4.9 µs to issue a mark on the 18th and 4.5,
4.4 and 5.2 in three runs today. The plain evaluation, the least of seven
rounds, was 150 µs in both runs of the record. A profile of a pass this
short is to be read with the plain time of the same session beside it.

Two of the device's numbers are not all its work. `device.neighbors` begins
at the first device call, and the device has nothing to do while the host
packs the input of the search: up to 22 µs of it, the host's
`issue.neighbors`, is that wait. And `device.download` ends at a mark the
host issues once it has the results, so it holds the host's return from its
wait. `StageTimes` says how the two clocks bound the device's waiting in the
other stages (here 3.7, 3.6, 4.3 and 16.5 µs at most for the environment,
the embedding, the descriptor and the fitting nets; the probe says less).
Stage times printed before today were taken with a wait after every stage
and are not comparable. All three frames in both precisions are in the
records.

**What the neighbor search waited for.** Stopped after each of its steps on
a probe build, by marks around the kernel on an idle device (which include
its launch call), the search of 88 atoms took 6.4 µs to launch and return at
once, 23.7 through the scan of the cells, 24.0 through the exact distances,
24.7 through the clearing of the slots and 29.8 in all: 17 of its 30 µs were
the scan. In the scan one warp walks the 27 cells of a center's stencil, and
it had the cell and the periodic image of each from a division for every
axis. A 32-bit division by a number the kernel is given takes a warp 27 ns,
as long as fourteen float multiply-adds one after the other
(`arithmetic_costs`), and a center waits for each. The scan now divides once
for an axis and steps from there, and it takes the cells along the last
axis, which lie one after the other in the grid with their atoms, as one run
of atoms: fewer bounds to read and fuller batches of 32 for the lanes. The
atoms come by in the order of the scan cell by cell, so the candidates, and
with them the list, are the same; the serial path for centers with more
neighbors than the buffer holds is as it was. By the same marks on probe
builds, the kernel for 5,632 atoms took 166 µs with the divisions, 142.5
with the steps and 116 with the runs too (to 4 Å: 87.7, 69.3 and 52.5), and
the one for 88 atoms 29.0 and then 22.7. A search with its packing and a
wait for the device, the kernel of 46a2f20 and this one alternated in five
rounds, the least of each (`neighbor_search_costs`): 37.1 → 29.6 µs for 88
atoms, 60.4 → 51.4 µs for 704 atoms, 313.0 → 279.9 µs for 5,632 atoms.

**Wider blocks for the forces of few centers.** The force kernel of se_e2_a
and se_e2_r is a block for a center, and one of its steps takes the neighbor
slots of the center a warp each, the warps of the block in turns: with 256
threads instead of 128, eight warps are through 212 slots in 27 turns
instead of 53. Whether a pass is sooner done with them goes by how many
blocks it has, by the precision and by the descriptor. One build with blocks
of 128 threads for every pass against blocks of 256 for every pass
(`--wide-forces 0` and `--wide-forces 1000000`), alternated in seven rounds,
the least of each: what the wider blocks add to a whole evaluation or take
off it. The centers are the atoms of the pass times its models, the blocks
of the kernel; the frames are HAP frames of the sealed test, the batches
copies of one frame:

| centers | the pass | se_e2_a, float32 | se_e2_r, float32 | se_e2_a, float64 | se_e2_r, float64 |
|---:|---|---:|---:|---:|---:|
| 54 | a frame of 54 atoms | −4.5% | −4.3% | −0.4% | −2.9% |
| 88 | a frame of 88 atoms | −4.8% | −3.9% | −0.3% | −3.0% |
| 108 | two frames of 54 | −3.9% | −3.2% | 0.0% | −3.4% |
| 162 | three frames of 54 | −2.1% | −1.0% | +0.6% | −0.7% |
| 169 | a frame of 169 atoms | −3.0% | −1.6% | +0.3% | −1.1% |
| 176 | two frames of 88 | −2.8% | −3.0% | +0.6% | −0.4% |
| 192 | water, a frame of 192 atoms | −1.2% |  | +0.1% |  |
| 216 | four frames of 54 | −1.6% | −0.6% | +0.6% | −0.5% |
| 224 | a frame of 224 atoms | −2.8% | −2.7% | +0.2% | −0.1% |
| 264 | three frames of 88 | +0.9% | −0.7% | +0.2% | +0.9% |
| 270 | five frames of 54 | +1.5% | 0.0% | +0.3% | +0.8% |
| 352 | four frames of 88 | +0.4% | −1.0% | +0.3% | +1.2% |
| 352 | four models, a frame of 88 atoms | −1.1% |  | +0.1% |  |
| 528 | six frames of 88 | +2.7% | +3.9% | +0.1% | +2.7% |
| 896 | four models, a frame of 224 atoms | +3.2% |  | −1.4% |  |
| 1,536 | water, a frame of 1,536 atoms | +0.9% |  | +0.4% |  |
| 12,288 | water, a frame of 12,288 atoms | +2.4% |  | +0.2% |  |

The narrow setting against itself is 0.3% apart in the middle and 1.7% at
most (3 of 68 cases over 1%). The frame of 88 atoms timed again through
`--bench-batches`: −4.9% and −4.8% in float32, −0.5% and −2.4% in float64.
With an se_e3 descriptor beside the se_e2_a one, at 88, 169 and 224 atoms:
−3.5%, −1.5% and −1.1% in float32 and −0.7%, +0.2% and +0.5% in float64.

In float32 the wider blocks take 3% to 5% off an evaluation up to 108
centers and 0.6% to 3% from 162 to 224. From 264 to 352 the two widths are
within 1.5% of each other, the sign going either way, which is what one
setting differs from itself by in the worst of these cases; from 528 on the
wider blocks add 1% to 4%. In float64 they take 2.4% to 3.4% off an
evaluation with se_e2_r up to 108 centers and less than 1.2% from 162 to
224, and add 1% to 3% from 264 on. An evaluation with se_e2_a in float64 is
within 0.6% either way at every size but one, the committee of 896 centers,
1.4% shorter. Why the gain ends where it does was not measured.

A float32 pass of at most 224 centers therefore takes the wider blocks, a
float64 pass of at most 108, and every other pass the blocks of 128
(`native::gpu_model::WIDE_FORCE_CENTERS_F32` and `WIDE_FORCE_CENTERS_F64`,
`set_wide_force_centers`, the evaluator's `--wide-forces`; `force_threads`
says which a pass took). The forces of the two widths differ by the rounding
of a center's sums: at most 8e-14 eV/Å on the HAP frames, where two runs of
one program differ by 3e-14, the forces being sums of atomic additions. The
energies are the same to the last bit. (Since the section of 2026-11-20
above the limits are 352 and 224, measured again with the sums of a block
formed across its warps.)

**Measured.** The build before (46a2f20) and this one with `--compress 0.5`,
alternated in seven rounds in one session, the least of each kept, before →
after. Trained HAP models on frames of the sealed test, microseconds for
energy, forces and virial (`--bench 3000`):

| frame | precision | se_e2_a to 6 Å | se_e2_r to 6 Å | se_e3 to 4 Å | se_e2_a to 6 Å with se_e3 to 4 Å |
|---|---|---:|---:|---:|---:|
| 88 atoms | float32 | 165 → 150 | 126 → 113 | 136 → 128 | 227 → 214 |
| 88 atoms | float64 | 396 → 385 | 197 → 183 | 215 → 206 | 502 → 494 |
| 169 atoms | float32 | 203 → 188 | 157 → 143 | 174 → 165 | 284 → 270 |
| 169 atoms | float64 | 698 → 689 | 293 → 285 | 334 → 323 | 854 → 844 |
| 224 atoms | float32 | 220 → 209 | 175 → 164 | 198 → 189 | 303 → 292 |
| 224 atoms | float64 | 728 → 719 | 319 → 312 | 379 → 368 | 906 → 899 |

The two changes apart, for the models with a two-body force kernel and the
passes that take the wider blocks: before → with the scan alone
(`--wide-forces 0`) → with the wider blocks too:

| frame | precision | se_e2_a to 6 Å | se_e2_r to 6 Å | se_e2_a to 6 Å with se_e3 to 4 Å |
|---|---|---:|---:|---:|
| 88 atoms | float32 | 165 → 157 → 150 | 126 → 118 → 113 | 227 → 221 → 214 |
| 88 atoms | float64 | 396 → 388 → 385 | 197 → 189 → 183 | 502 → 495 → 494 |
| 169 atoms | float32 | 203 → 192 → 188 | 157 → 147 → 143 | 284 → 275 → 270 |
| 224 atoms | float32 | 220 → 213 → 209 | 175 → 168 → 164 | 303 → 294 → 292 |

Other passes; where the blocks stay at 128 threads the scan is the one
difference:

| pass | centers | precision | threads of a force block | before → after |
|---|---:|---|---:|---:|
| four se_e2_a models, a frame of 88 atoms | 352 | float32 | 128 | 357 → 349 |
| four se_e2_a models, a frame of 88 atoms | 352 | float64 | 128 | 1,055 → 1,046 |
| four se_e2_a models, a frame of 224 atoms | 896 | float32 | 128 | 626 → 619 |
| four se_e2_a models, a frame of 224 atoms | 896 | float64 | 128 | 2,635 → 2,626 |
| se_e2_a, one frame of 88 atoms | 88 | float32 | 256 | 165 → 151 |
| se_e2_a, two frames of 88 atoms | 176 | float32 | 256 | 199 → 188 |
| se_e2_a, three frames of 88 atoms | 264 | float32 | 128 | 251 → 244 |
| se_e2_a, four frames of 88 atoms | 352 | float32 | 128 | 289 → 279 |
| se_e2_a, six frames of 88 atoms | 528 | float32 | 128 | 412 → 403 |
| se_e2_a, one frame of 88 atoms | 88 | float64 | 256 | 396 → 385 |
| se_e2_a, two frames of 88 atoms | 176 | float64 | 128 | 688 → 680 |
| se_e2_a, three frames of 88 atoms | 264 | float64 | 128 | 995 → 986 |
| se_e2_a, four frames of 88 atoms | 352 | float64 | 128 | 1,053 → 1,043 |
| se_e2_a, six frames of 88 atoms | 528 | float64 | 128 | 1,644 → 1,633 |
| se_e2_a, water, a frame of 192 atoms | 192 | float32 | 256 | 225 → 215 |
| se_e2_a, water, a frame of 192 atoms | 192 | float64 | 128 | 721 → 715 |
| se_e2_a, water, a frame of 1,536 atoms | 1,536 | float32 | 128 | 906 → 898 |
| se_e2_a, water, a frame of 1,536 atoms | 1,536 | float64 | 128 | 4,376 → 4,367 |
| se_e2_a, water, a frame of 12,288 atoms | 12,288 | float32 | 128 | 5,252 → 5,218 |
| se_e2_a, water, a frame of 12,288 atoms | 12,288 | float64 | 128 | 33,299 → 33,269 |

- The scan alone takes 6 to 11 µs off an evaluation of a HAP frame, for
  every model in both precisions (24 cases: 6.4 to 11.1 µs), se_e3 included,
  which has no two-body force kernel.
- The wider blocks take another 2 to 7 µs off a float32 evaluation of at
  most 224 centers (0.7% to 4.6%: most for the 88-atom frame, least beside
  an se_e3 descriptor at 224 atoms), and 5.9 µs (3.1%) off the float64
  evaluation of the 88-atom frame with se_e2_r. For se_e2_a in float64 at 88
  atoms the numbers say 3.4 µs (0.9%) here and 0.3% to 0.5% in the
  comparison of the widths above, which is what a setting differs from
  itself by.
- Together, for the pipeline's path (se_e2_a with tables in float32): 165 to
  150 µs at 88 atoms (9%), 203 to 188 at 169 (8%) and 220 to 209 at 224
  (5%). For se_e2_r: 126 to 113, 157 to 143 and 175 to 164 (10%, 9%, 7%).
- Batches, committees and float64 passes past the limits gain 6 to 12 µs,
  from the scan. The water frames of 1,536 and 12,288 atoms gain 8 to 9 and
  30 to 33 µs (in the first run 2 to 10 and 59 to 112): a fraction of a
  percent of 0.9 to 33 ms.
- The build before against itself is 0.19% apart in the middle and 0.82% at
  most; none of the 44 cases is over 1%. No frame left its tables.
- A first run of seven rounds (`-r1`) was made with the build before float64
  had a limit of its own. For the HAP frames in float32 its numbers are
  within 3 µs of these before and within 1.3 µs after (165 → 150, 200 → 187
  and 219 → 208 for se_e2_a), and its float64 numbers show the scan alone.

**What gave nothing.** Each on a probe build, alternated with the build as
it was, the least of four or five rounds, se_e2_a with tables, µs for the
88-atom frame in float32 unless said otherwise:

- The reads of a loop from global memory issued in groups of four or eight
  ahead of the arithmetic that waits for them, the sums in the order they
  had (the middle kernel of the fitting nets, the sums of the descriptor
  kernel, the first step of the force kernel): 167.3 → 168.9 and 167.6; at
  224 atoms 222.1 → 223.9 and 220.4. The same for the copies of the tile
  kernels into shared memory: 167.3 → 167.3, at 224 atoms 222.1 → 222.9.
- Two or four neighbor slots of a warp at a time in the force kernel, so
  that their reads overlap: 167.3 → 168.1 and 164.0 in float32, and worse in
  float64: 400 → 428 and 415 at 88 atoms, 731 → 784 and 765 at 224.
- A first read of the lines of the search input by all lanes at once before
  the scan: with the new scan 158.4 → 157.9.
- Blocks of 256 threads for the descriptor kernel: 165.9 → 164.7. Blocks of
  512 for the force kernel: 159.7 against 159.5 with 256, and at 224 atoms
  229.6 against 218.1 with 128.

**What this costs.**

- A profile is of an evaluation with marks in it: 180 µs for the 88-atom
  frame in float32 where a plain one takes 151, with up to 5 µs too many on
  a stage of so short a pass. Its numbers are not those of profiles printed
  before: `stages_ms` has `issue` and `device` where it had one number for a
  stage, and `bench_omnimd_gpu.py` writes it down as it comes.
- The force kernel has two widths, chosen by two numbers measured on one
  card (an RTX 4090 with 144 multiprocessors) with the HAP models and one
  water model; the evaluator's `--wide-forces` moves the limit.
- Passes of more than 224 centers, and float64 passes of more than 108, gain
  from the scan only.
- The forces of a frame evaluated alone and in a batch past the limit now
  differ by the rounding of the two widths (8e-14 eV/Å at most on the HAP
  frames) on top of what two runs differ by anyway (3e-14).

**Not done.** What an evaluation of the 88-atom frame still takes: the
fitting nets 62 of 158 µs, the search 28, the forces 25, the copy back with
the host's return 15, the descriptor 11, the tables 11 and the environment 6
(the device's times with one stage marked). The fitting nets were not made
shorter by reading their weights in groups (above); what they wait for was
not found. The search is one warp's work for a center from end to end, scan
and ranking; several warps for a center were not tried. A neighbor list kept
over several steps would take the search out of most evaluations of a run;
the engine has none. The widths were not tried between 108 and 162 centers
in float64 or between 224 and 264 in float32, nor with fewer than 54. All
times are of the evaluator's `--bench`: no run of the engine was timed. The
trainer's stage times (`training.profile_stages`) still wait for the device
after every stage.

**Tests** (on this machine; the GPU suites do not run in CI).
`neighbor_scan_takes_the_cells_of_any_grid_in_runs` (`gpu/tests/device.rs`)
has the search against the reference for periodic boxes with one, two and
five cells along the last axis, with one cell along the middle and along the
first, and a skewed one, and for an open slab and an open rod, each by the
warp path, by the serial path and with a buffer of seven;
`systems_in_one_search_do_not_see_each_other` has two open clusters stored
side by side. `marks_time_the_device_work_between_them` has the marks on a
stream of its own. In `native/tests/gpu_parity.rs`,
`few_centers_take_wider_blocks_in_the_two_body_force_kernels` has the width
a pass takes at the limit and one center past it, for frames, batches,
chunks and a committee, with the limit of each precision and for both
descriptors, with the same energies and forces within 1e-11 either way, and
`the_stages_of_an_evaluation_are_timed_by_the_device` has both clocks adding
up, for a pass in chunks, for a frame that leaves its tables and for an
evaluation that fails.

A mutation round on the scan, the marks, the stage clock, the sums of the
stage times and the choice of the block width had 85 mutants. 83 were caught
by the tests as first written, and two showed gaps that have checks now: an
open box that scans a cell too many (in the layout of a single system the
cells past the end read as empty; two open clusters stored side by side
catch it), and a setter that kept the limit at the default or below (a pass
of four frames with a limit above the default). Five more came with the
limit of float64 and were caught, and the eleven of the block width ran
again on the changed file: all 90 are caught.

Locally: workspace 234, engine with `native-gpu` 93, GPU crates 190, each in
release and debug; `cargo fmt --check` clean; the legacy `cuda` features
compile.

Files: `hap-eval-small-pass-rtx4090-2026-11-19.json` (before and after; and
`-r1`, the first run), `hap-eval-force-blocks-rtx4090-2026-11-19.json` (the
two widths), `hap-eval-stages-rtx4090-2026-11-19.json` (the stage times of
all three frames in both precisions),
`hap-eval-stages-one-marked-rtx4090-2026-11-19.json` (the probe with one
stage marked, beside a mark after every stage in the same session) and
`neighbor-search-scan-rtx4090-2026-11-19.json` (the search alone). The
probe builds are not in the repository, and neither are the numbers of the
paragraphs that name one without a record; the probes
`device_times_by_marks`, `arithmetic_costs` and `neighbor_search_costs` are
in `gpu/tests/costs.rs`.

# The rows of se_e3 laid out on the device, 2026-11-18

An se_e3 descriptor has a row for every pair of an atom's neighbors, and
the rows of a frame are laid out from the number of neighbors every atom
holds. The host made that layout: a kernel counted, the counts came back,
the host added up n(n + 1)/2 for every atom and sent the first rows down
again. That is a copy back to the host in the middle of every evaluation,
the one thing the pipeline otherwise avoids: the host waits for all that
is queued, and the device then stands still while the host queues the
rest. The two sections below name it as not done.

**What the host needs the rows for.** Three things: to launch the embedding
nets over them, to end a chunk where they would be too many, and to size
the buffers that hold them. With tables for the nets (since this morning)
nothing is launched over the rows: every kernel of the descriptor has a
block for an atom and reads the first row of its atom from the device.
What is left are the chunks and the sizes, and a frame that is one chunk
even if every neighbor slot of every atom is full needs neither answered:
its buffers are made for that many rows (an allocation from the pool costs
0.4 µs at any size from 8 KB to 256 MiB, `gpu/tests/costs.rs`), and the
rows of one model of a committee are that far from those of the next.

**What is done.** For such a pass a kernel of one block makes the layout
(`se_e3_layout`): a thread for every atom finds the number of its
neighbors of each type by halving (they fill the first slots of their
type), and a scan over the block's shared memory adds up the rows. Nothing
comes back from the device before the results. The conditions, all of
them: tables for every se_e3 descriptor of the model in this pass; at most
1,024 atoms in the pass, the threads of a block (`set_layout_atoms` takes
fewer); one chunk by atoms; and for every se_e3 descriptor atoms ×
slots(slots + 1)/2 rows within what a chunk may hold. Any other pass goes
as before, and `GpuPotential::count_downloads` counts those: a model
without tables, a frame that left its tables and is evaluated again with
the nets, a large frame, a large batch. New in the interface of
`native::gpu_model`: `LAYOUT_ATOMS`, `layout_atoms`, `set_layout_atoms`,
`count_downloads`, and `device_row_starts`, which brings the layout of a
table of slots back for the tests of the kernel; the evaluator's `--bench`
lines have `count_downloads`.

**Measured.** The build before (ab943ea) and this one with `--compress
0.5`, alternated in six rounds in one session, the least of each kept,
before → after. Trained HAP models on frames of the sealed test,
microseconds for energy, forces and virial (`--bench 3000`):

| frame | precision | se_e3 to 4 Å | se_e2_a to 6 Å with se_e3 to 4 Å | the earlier hybrid | se_e2_a to 6 Å, no se_e3 |
|---|---|---:|---:|---:|---:|
| 88 atoms | float32 | 154 → 135 | 245 → 225 | 176 → 151 | 163 → 164 |
| 88 atoms | float64 | 231 → 214 | 515 → 493 | 228 → 202 | 391 → 391 |
| 169 atoms | float32 | 192 → 172 | 302 → 282 | 187 → 165 | 199 → 200 |
| 169 atoms | float64 | 351 → 330 | 869 → 846 | 261 → 236 | 687 → 685 |
| 224 atoms | float32 | 217 → 196 | 319 → 299 | 202 → 181 | 218 → 217 |
| 224 atoms | float64 | 396 → 375 | 922 → 899 | 294 → 274 | 716 → 716 |

The water benchmark models (untrained), a frame of 192 atoms and one of
1,536, which is past the limit and goes as before:

| frame | precision | se_e3 to 6 Å | se_e2_a to 6 Å with se_e3 to 4 Å |
|---|---|---:|---:|
| 192 atoms | float32 | 446 → 422 | 313 → 291 |
| 192 atoms | float64 | 1,106 → 1,082 | 884 → 862 |
| 1,536 atoms | float32 | 2,212 → 2,211 | 1,239 → 1,238 |
| 1,536 atoms | float64 | 6,269 → 6,265 | 5,089 → 5,086 |

Batches of frames of 192 water atoms in one pass (`--bench-batches`),
microseconds a pass; six frames are past the limit:

| frames | atoms | precision | se_e3 to 6 Å | se_e2_a to 6 Å with se_e3 to 4 Å |
|---:|---:|---|---:|---:|
| 1 | 192 | float32 | 450 → 420 | 317 → 293 |
| 1 | 192 | float64 | 1,108 → 1,079 | 883 → 861 |
| 2 | 384 | float32 | 642 → 617 | 434 → 408 |
| 2 | 384 | float64 | 1,883 → 1,854 | 1,374 → 1,346 |
| 3 | 576 | float32 | 961 → 938 | 610 → 585 |
| 3 | 576 | float64 | 2,802 → 2,784 | 2,085 → 2,055 |
| 4 | 768 | float32 | 1,313 → 1,295 | 714 → 696 |
| 4 | 768 | float64 | 3,415 → 3,398 | 2,578 → 2,551 |
| 5 | 960 | float32 | 1,584 → 1,548 | 873 → 856 |
| 5 | 960 | float64 | 4,185 → 4,173 | 3,309 → 3,279 |
| 6 | 1,152 | float32 | 1,794 → 1,800 | 1,012 → 1,020 |
| 6 | 1,152 | float64 | 5,009 → 5,039 | 3,881 → 3,871 |

- With an se_e3 descriptor and the rows laid out on the device (42 cases)
  an evaluation is 12 to 36 µs shorter, 22 in the middle. For the HAP
  frames that is 6% to 14% of an evaluation in float32 (18 to 25 µs of 154
  to 319) and 2% to 12% in float64 (17 to 27 µs of 228 to 922).
- The model without se_e3 is the control: nothing on its path changed, and
  it is within 0.5% (-1.0 to +1.6 µs). The passes of more than 1,024 atoms
  go as before and are within 0.7%, which at their length is -30 to +10
  µs: what a session scatters at a millisecond and more.
- In batches the gain is the same up to 384 atoms (23 to 30 µs). From 576
  to 960 atoms the numbers say 12 to 36 µs, which is within that scatter
  for passes of 0.6 to 4 ms: such a pass waits for the device, not for the
  host, and the layout kernel runs on one multiprocessor.
- What it costs is device memory. The buffers of the rows are made for
  full slots, and the pool keeps them between evaluations: for the HAP
  se_e3 descriptor (76 slots, 2,926 rows an atom at most, 240 to 280 in
  these frames) 4.1 MB for 88 atoms where the rows take 0.34 and 10.5 MB
  for 224 where they take 1.0, in float32; for 960 water atoms (138 slots,
  9,591 rows an atom at most, 3,559 held) 147 MB where they take 55, and
  258 MB in float64. A pass whose full slots would not fit a chunk is laid
  out on the host as before.
- The batches are one frame of 192 atoms repeated, and all times are of
  the evaluator's `--bench`: no run of the engine was timed.
- A first run of four rounds (`...-r1.json`) was made on a machine less
  quiet: its control cases are up to 2.1% apart, and its gains on the HAP
  frames 15 to 35 µs. The tables are from the second run, of six rounds.
- Before the change a probe that left out the copy back alone (the counts
  of the first evaluation used again, the count kernel and the upload
  kept) had saved 18 to 30 µs on the HAP frames of 88 and 224 atoms.

**Tests** (`native/tests/gpu_parity.rs`, on this machine; the GPU suites do
not run in CI). The kernel against the sums it stands for, to the row: for
1, 2, 31, 32, 33, 63, 64, 65, 500, 1,023 and 1,024 atoms, with atoms that
hold nothing, atoms with every slot full, neighbors that are the atom 0, a
type without slots, the slots of the water model, and 6,000 slots, whose
rows pass thirty-two bits; 1,025 atoms are refused. Where the layout is
made, by the count of the passes that came back: with nets, with tables,
at the limit of atoms and one below it, in chunks one atom short of the
frame, with room for the rows of full slots and for ten rows less, in
batches of 1,000 and 1,125 atoms, for a frame that leaves the tables, in
float32, for a hybrid of two se_e3 descriptors and a radial one, and for
one whose se_e3 descriptors have five slots and 240; each time against the
CPU reference or against the layout made on the host.
The models of a committee, with every slot of every atom full, so that
the rows of one end where those of the next begin, and with a row budget
that holds one model's rows and not three.

A mutation round on the layout kernel, on what the host takes for the rows
and on when the layout is made on the device had 30 mutants. 27 were
caught by the tests as first written; three showed gaps that now have
checks:

- A bound one row an atom short of full slots. The test of the committee
  meant to have every slot of every atom full and did not: with two types
  the nearest neighbors of any type are taken first, as many as there are
  slots, and of those at most the slots of each type, which need not fill
  them. Nothing was at the bound, then. The test has one type now.
- The rows a chunk may hold, not shared among the models of a committee.
- Every se_e3 descriptor of a hybrid given the bound of the first.

With these all 30 are caught (the three, and the three next to them in the
list, ran again). The 42 mutants of the same file from the round of this
morning (the tables of a descriptor, the kernels that read them, the host
side) ran again on the changed file: all caught.

Locally: workspace 232, engine with `native-gpu` 93, GPU crates 186, each
in release and debug; `cargo fmt --check` clean; the legacy `cuda` features
compile.

**Not done.** The nets path keeps the copy back: its embedding kernel is
launched over the rows. So does the trainer. A pass of more than 1,024
atoms has it too, where it is 20 µs of milliseconds. The layout kernel
runs on one multiprocessor, with two barriers for every round of its scan;
for passes near its limit with thousands of pairs an atom the gain is
within what the timings scatter, and whether a faster scan would show
there was not tried.

Files: `hap-eval-se-e3-layout-rtx4090-2026-11-18.json` (and `-r1`, the
first run); the probe of allocations by size is `allocation_costs_by_size`
in `gpu/tests/costs.rs`.

# Tables in pieces of uneven length for se_e2_a and se_e2_r, 2026-11-18

`--compress` (`compress_min_distance` in the engine) now gives the nets of
se_e2_a and se_e2_r the kind of table that the nets of se_e3 got earlier
the same day (the section below): pieces as long as the net allows, each
within a tolerance of its net, found from the bits of the input. The tables
with a knot every `step` that these descriptors had (se_e2_a since
2026-11-10, se_e2_r since 2026-11-12) are gone, and their code with them
(`ScalarTable` of the gpu crate). What the tables are and how they are
made is in [`native/README.md`](../../native/README.md#embedding-tables).

**What changes for whoever asks for tables.**

- `table_step` (`:STEP` of `--compress`) is no distance between knots any
  more. It names a tolerance by the table of one step it stands for: 1e-13
  of the largest value of a net at 0.01 and (step/0.01)⁶ times that at
  another step, with 1e-14 at best in float64 and 1.5e-8 in float32.
- The tables reach to a fifth of the distance asked for at that tolerance
  all the way. They had ten times the step below the distance asked for.
- The tables of se_e3 end there too, exactly. They went on to the next
  power of two of θ, so that a pair somewhat closer than a fifth of the
  distance asked for was still looked up; such a frame now goes to the
  nets.
- A request for tables can now be refused for an se_e2_a or se_e2_r model
  as well, when a net turns faster than the precision of its input can
  follow; the potential then keeps its nets. None of the models here is.
- `omnimd-native-gpu-eval` prints the pieces of all tables.

**Against the nets.** The 83 frames of the HAP sealed test (largest force
component 6.2 eV/Å), `--compress 0.5`, four models of each kind, float64.
The largest difference from the same model with its exact nets, with the
tables of one step (the build of 67e730a) → with these; the tables of a
model, and the time to make them:

| models | energy (eV/atom) | force (eV/Å) | virial (eV) | tables (MiB) | made in (s) |
|---|---:|---:|---:|---:|---:|
| se_e2_a to 6 Å, the pipeline's models of iteration 4 (DeePMD-kit) | 8.4e-10 → 1.3e-13 | 3.9e-6 → 7.8e-11 | 2.0e-5 → 3.5e-10 | 392 to 393 → 202 to 216 | 0.28 to 0.31 → 0.49 to 0.56 |
| se_e2_a to 6 Å, trained by omniMD | 2.3e-11 → 1.3e-13 | 2.1e-7 → 1.4e-10 | 8.1e-7 → 6.8e-10 | 392 → 159 to 182 | 0.28 to 0.31 → 0.41 to 0.48 |
| se_e2_a to 4 Å, trained by omniMD | 2.1e-6 → 9.1e-14 | 1.1e-3 → 1.1e-10 | 6.4e-3 → 2.7e-10 | 352 → 135 to 148 | 0.25 to 0.26 → 0.37 to 0.42 |
| se_e2_r to 6 Å, trained by DeePMD-kit for 20,000 steps | 1.3e-13 → 1.8e-13 | 1.1e-10 → 1.1e-10 | 3.0e-10 → 4.4e-10 | 392 to 394 → 121 to 137 | 0.28 to 0.29 → 0.28 to 0.31 |
| se_e2_r to 6 Å, trained by omniMD | 7.1e-9 → 1.3e-13 | 9.0e-6 → 4.4e-11 | 4.9e-5 → 1.8e-10 | 392 → 165 to 183 | 0.28 to 0.30 → 0.40 to 0.44 |
| se_e2_a to 4 Å with se_e2_r to 6 Å, trained by omniMD | 2.1e-9 → 8.1e-14 | 5.5e-6 → 1.5e-10 | 1.3e-5 → 2.7e-10 | 744 → 306 to 323 | 0.52 to 0.55 → 0.78 to 0.85 |
| se_e2_a to 6 Å with se_e3 to 4 Å | 3.2e-12 → 1.3e-13 | 2.1e-8 → 8.6e-11 | 6.3e-8 → 3.6e-10 | 432 to 435 → 168 to 192 | 0.37 to 0.39 → 0.42 to 0.49 |
| the earlier hybrid, se_e2_a to 5 Å with se_e3 to 3.2 Å | 1.5e-11 → 1.3e-13 | 1.9e-7 → 2.1e-10 | 9.3e-7 → 4.3e-10 | 146 to 148 → 104 to 113 | 0.15 to 0.16 → 0.24 to 0.27 |
| se_e3 to 4 Å | 1.8e-13 → 1.8e-13 | 1.6e-10 → 1.6e-10 | 6.4e-10 → 6.4e-10 | 48 to 50 → 48 to 50 | 0.11 to 0.12 → 0.11 |

- With these tables the forces of every kind of model are within 2.1e-10
  eV/Å of those of its nets. The tables of one step were as close for one
  kind, the se_e2_r models that DeePMD-kit trained for 20,000 steps, whose
  weights are no larger than 1.1; for the others, whose weights reach 2.1
  to 6.0 (300,000 steps of omniMD, or the pipeline's own training), they
  were 2.1e-8 to 1.1e-3 away.
- The se_e2_a models with a cutoff of 4 Å (omniMD, 300,000 steps, the
  angular part of the hybrids of 2026-11-16 trained alone) are the kind the
  tables of one step missed most: 1.1e-3 eV/Å, in float32 as well (below).
  At the worst place of the worst net of one of them a table with a knot
  every 0.01 is 7e-4 of the largest value of the net off, and 1e-2 of its
  largest slope.
- What it costs in float64: the tables take longer to make for every kind
  but the one above, 0.24 to 0.85 s for a model where they took 0.15 to
  0.55 (the pipeline's models 0.5 s from 0.3). They are 1.3 to 3.2 times
  smaller (the pipeline's 1.8 to 1.9 times), not the factor of float32.
- se_e3 is as it was: the same pieces, to the same numbers.
- No frame left the tables, of either kind.
- (The section below has 2.2e-7 where the second row has 2.1e-7 for the
  tables of one step: the same 2.149e-7, rounded twice there.)

In float32 a table cannot be closer to its net than the net is computed,
so the differences are those of rounding. The largest difference of a force
component (eV/Å) from the float32 nets of the same model, and from its
float64 nets, where the float32 nets themselves are in the third column:

| models | from the float32 nets: tables of one step, these | float32 nets from the float64 nets | tables of one step from the float64 nets | these from the float64 nets | tables (MiB) | pieces |
|---|---:|---:|---:|---:|---:|---:|
| se_e2_a to 6 Å, the pipeline's models of iteration 4 (DeePMD-kit) | 6.4e-6, 9.8e-6 | 8.9e-6 | 8.7e-6 | 6.3e-6 | 196 to 197 → 13.3 to 14.3 | 5,659 to 6,103 |
| se_e2_a to 6 Å, trained by omniMD | 7.6e-6, 9.1e-6 | 7.7e-6 | 8.9e-6 | 7.3e-6 | 196 → 10.4 to 12.0 | 4,427 to 5,103 |
| se_e2_a to 4 Å, trained by omniMD | 1.1e-3, 5.4e-6 | 7.3e-6 | 1.1e-3 | 5.7e-6 | 176 → 8.9 to 9.6 | 3,785 to 4,060 |
| se_e2_r to 6 Å, trained by DeePMD-kit for 20,000 steps | 6.2e-6, 7.5e-6 | 5.8e-6 | 6.2e-6 | 4.4e-6 | 196 to 197 → 7.8 to 8.7 | 3,320 to 3,691 |
| se_e2_r to 6 Å, trained by omniMD | 1.9e-5, 1.8e-5 | 3.3e-5 | 3.1e-5 | 3.1e-5 | 196 → 10.7 to 11.9 | 4,553 to 5,061 |
| se_e2_a to 4 Å with se_e2_r to 6 Å, trained by omniMD | 6.6e-6, 6.4e-6 | 7.1e-6 | 8.0e-6 | 5.6e-6 | 372 → 20 to 22 | 8,569 to 9,180 |
| se_e2_a to 6 Å with se_e3 to 4 Å | 5.3e-6, 5.8e-6 | 5.2e-6 | 8.0e-6 | 6.3e-6 | 200 → 11.8 to 13.1 | 6,918 to 7,604 |
| the earlier hybrid, se_e2_a to 5 Å with se_e3 to 3.2 Å | 8.7e-6, 1.0e-5 | 6.6e-6 | 9.7e-6 | 7.7e-6 | 62 to 63 → 7.3 to 7.8 | 6,126 to 6,358 |
| se_e3 to 4 Å | 1.3e-5, 1.3e-5 | 8.5e-6 | 9.5e-6 | 9.5e-6 | 4.0 to 4.1 → 4.0 to 4.1 | 3,982 to 4,121 |

- From the float32 nets of their model these tables are further than the
  tables of one step were in five kinds (the first, the second, the fourth
  and the two hybrids with se_e3, by 9% to 53%), closer in three (the 4 Å
  models by a factor of 200, the other two by 1% and 4%), and the same for
  se_e3.
- From the float64 nets they are closer than the tables of one step were in
  all eight kinds with a two-body descriptor (by 2% for the se_e2_r models
  trained by omniMD). They are closer than the float32 nets themselves in
  six of them; for the two hybrids with se_e3 they are further (6.3e-6
  against 5.2e-6, 7.7e-6 against 6.6e-6), as for se_e3 alone.
- The float32 tables of a model with two-body descriptors are 8 to 25 times
  smaller than they were (the pipeline's 14 to 15 times: 13 to 14 MiB from
  196), and are made in 0.04 to 0.11 s where they took 0.07 to 0.38.

**The step.** The pipeline's model 0 on the same frames, by the step asked
for (float64; the float32 tables are the same 13.3 MiB and 5,659 pieces
from 0.005 to 0.05, all at the 1.5e-8 that float32 has at best):

| `table_step` | tolerance | force (eV/Å) | tables |
|---:|---:|---:|---|
| 0.005 | 1e-14 (the best) | 1.3e-11 | 58,377 pieces, 268 MiB |
| 0.01 | 1e-13 | 7.8e-11 | 44,096 pieces, 202 MiB |
| 0.02 | 6.4e-12 | 2.5e-9 | 20,915 pieces, 96 MiB |
| 0.05 | 1.6e-9 | 2.7e-7 | 8,027 pieces, 37 MiB |

With the step 0.05 the tables are a tenth of what the tables of one step
took at 0.01 (393 MiB), and nine times closer than those were on this
model (2.4e-6 eV/Å).

**Every model on disk.** All 150 `*.native.json` under `bench/cases`, one
frame each (the 88 atoms of bulk HAP for the models trained on the HAP
data, the 192 atoms of the water benchmark for its five models),
`--compress 0.5`, both builds, both precisions. Three of the files are
empty and are no models (`hap-iter0-hybrid/replay-4k/part-0`, `part-1`,
`hap-iter0-pre/omnimd-float32`); of the 147 models none is refused by
either build in either precision, and no frame leaves the tables.

| | tables of one step | these |
|---|---:|---:|
| float64: force from the nets (eV/Å), median of the models | 6.4e-10 | 1.4e-11 |
| largest | 8.9e-4 | 7.5e-11 |
| models further than 1e-10 | 79 | none |
| further than 1e-7 | 18 | none |
| further than 1e-6 | 6 | none |
| float64 tables (MiB), median and most | 392, 748 | 142, 350 |
| time to make (s), median and most | 0.29, 1.08 | 0.39, 0.86 |
| float32: force from the float32 nets (eV/Å), median | 2.9e-6 | 3.1e-6 |
| largest | 8.9e-4 | 1.8e-5 |
| float32 tables (MiB), median and most | 196, 374 | 9.4, 23 |
| time to make (s), median and most | 0.20, 0.40 | 0.05, 0.11 |

**Where the tables of one step were closer.** A net as smooth as an
untrained one is followed to rounding by a table with a knot every 0.01,
and by these tables to their tolerance. The models of the water benchmark
(seeded weights, 0.64 at most), 192 atoms, float64, the largest difference
of a force component from the nets: se_e2_a 8.5e-16 → 1.2e-14 eV/Å, se_e2_r
2.0e-16 → 9.9e-15, the hybrid of the two 4.7e-16 → 1.9e-13 (its largest
force is 0.037 eV/Å; with `table_step` 0.005 it is 5.5e-15). Against
DeePMD-kit's uncompressed model in float64 that is what the tables are off
by, 1.2e-14, 9.9e-15 and 1.9e-13 eV/Å at 192 and 1,536 atoms, where the
records of 2026-11-12 and 2026-11-16 have 8.6e-16, 2.0e-16 and 5.0e-16 at
192.

**Against DeePMD-kit on the HAP frames.** The pipeline's four models and
DeePMD-kit 3.1.3 (`DeepPot` on the CPU, float64), all 83 frames, the
largest difference over the four models (`hap_check.py` with both builds
today; the build before gives the numbers of 2026-11-11):

| omniMD mode | energy per atom (eV) | force (eV/Å) | virial (eV) |
|---|---:|---:|---:|
| float64 | 1.8e-13 | 5.6e-13 | 1.1e-12 |
| float64, tables | 8.4e-10 → 1.8e-13 | 3.9e-6 → 7.8e-11 | 2.0e-5 → 3.5e-10 |
| float32 | 3.4e-7 | 8.9e-6 | 1.1e-4 |
| float32, tables | 4.4e-7 → 2.9e-7 | 8.7e-6 → 6.3e-6 | 8.1e-5 → 5.0e-5 |

The errors against the DFT labels move by 6.1e-13 at most with float64
tables (eV per atom or eV/Å; 1.1e-8 with the tables of one step).

**Speed.** An evaluation costs what it did. Both builds with `--compress
0.5` on the same cases, alternated in four rounds in one session, the least
of each kept, before → after. HAP frames of the sealed test, microseconds
for energy, forces and virial (`--bench 3000`):

| frame | precision | se_e2_a to 6 Å, trained by omniMD | the pipeline's model 0 | se_e2_r to 6 Å | se_e2_a to 6 Å with se_e3 to 4 Å |
|---|---|---:|---:|---:|---:|
| 88 atoms | float32 | 181 → 182 | 183 → 181 | 139 → 141 | 280 → 281 |
| 88 atoms | float64 | 447 → 444 | 446 → 445 | 220 → 216 | 600 → 591 |
| 169 atoms | float32 | 221 → 220 | 221 → 220 | 171 → 171 | 339 → 338 |
| 169 atoms | float64 | 764 → 758 | 768 → 762 | 324 → 322 | 969 → 964 |
| 224 atoms | float32 | 243 → 242 | 242 → 242 | 193 → 191 | 358 → 356 |
| 224 atoms | float64 | 803 → 798 | 802 → 788 | 356 → 347 | 1,019 → 1,017 |

The water benchmark models, ms:

| atoms | precision | se_e2_a | se_e2_r | hybrid of se_e2_a and se_e2_r |
|---:|---|---:|---:|---:|
| 12,288 | float32 | 5.67 → 5.68 | 4.24 → 4.24 | 6.30 → 6.32 |
| 12,288 | float64 | 37.2 → 36.9 | 15.7 → 15.2 | 38.1 → 37.4 |
| 98,304 | float32 | 46.1 → 46.1 | 34.9 → 34.9 | 49.8 → 50.1 |
| 98,304 | float64 | 295 → 292 | 124 → 121 | 302 → 297 |

- After over before is 0.969 to 1.011 over the 36 cases: 0.989 to 1.011 in
  float32 (0.999 on average) and 0.969 to 0.997 in float64 (0.987). No
  slower on average in either precision, then; the largest difference of a
  case is 1.1% up, in float32. (The lookup through the cells of a table
  takes the place of a subtraction and a multiplication by the reciprocal
  of the step.)
- The tables of the water models (untrained, 4 nets, or 8 for the hybrid)
  are 6.2, 6.4 and 13 MiB in float64 where they were 17, 17 and 34, and
  0.4, 0.4 and 0.9 MiB in float32 where they were 8.6, 8.6 and 17.
- `bench_omnimd_gpu.py` on the three water cases (one run each, in the
  files below) gives the times with nets and with tables at all four
  sizes: se_e2_a with tables 0.256, 0.959, 5.73 and 46.2 ms in float32 and
  0.791, 4.79, 36.8 and 295 in float64.

**Tests.** `native/src/adaptive_table.rs` (run in CI): a table that counts
from elsewhere than zero and has one side, against its net, with the cells
of the side it lacks naming the pieces of the other; a feature that lies
between all the points a piece is checked at when the units are followed
over the places of the piece and not over its inputs; an origin that is no
number. `gpu/tests/device.rs`: a table that reaches less far than its
pieces go and not at all below zero, with inputs within, at the reach, past
it, past the pieces, below zero and not a number, each looked up within the
table and reported as the reach says, to the bit, in both precisions; what
is no reach, refused. `native/tests/gpu_parity.rs`: a pair of atoms just
outside and just inside a fifth of the distance asked for, for centers of
either type and for se_e3, goes to the tables and to the nets; models whose
nets do not depend on their input have one piece a table and side, which
counts the tables of every kind of descriptor and their sides (one side for
se_e2_a and se_e2_r, two for se_e3, one net for the two orders of a pair
of neighbor types, the members of a committee each their own), in both
precisions, with the size that goes with it; a net of an se_e2_a model
that float32 cannot tabulate, refused with its model, its types and its
place, while the committee goes on with its nets, and the same for se_e3
in a committee; a neighbor just inside the cutoff, down to the last
distance below it that a float64 holds, for several cutoffs and smoothing
radii, centers of either type and both precisions, stays in its table (the
switch there is rounding, and a place below zero would send the frame to
the nets; [`switch_rounding.py`](../../native/tools/switch_rounding.py)
shows by exact arithmetic that the kernel as written gives none, and for
which radii a product fused into its subtraction would).

A mutation round on the builder (34 mutants), the lookup and the reach on
the device (19), and the tables of a descriptor, the environment kernel,
the kernels that read the tables of se_e3 and the host side (42): all 95
are caught. Three of the checks above were written with the list and are
the only ones that catch their mutants: pieces on a side that no input
reaches (a table left right and only larger), the interval the units are
followed over for a table with an origin, and the model and types in the
message of a refusal. One mutant is left out as equivalent: pieces of a
two-body table to the power of two beyond the next one, where no input is
looked up. The first 76 ran before the last commit of the code, which
changed comments and usage texts; the 34 of the builder ran again after
the last change of its tests (the comparison of a table of one side with
the table of two, within rounding where it was bit for bit) and are caught
as before.

Locally: workspace 232, engine with `native-gpu` 93, GPU crates 183, each
in release and debug; `cargo fmt --check` clean; the legacy `cuda` features
compile. The GPU suites do not run in CI.

**Removed.** `ScalarTable`, `TableSegments`, `quintic_coefficients` and the
`scalar_table` kernel of the gpu crate, with their tests: nothing used them
any more, and an evaluation with the tables that replace them is within
1.1% of what it was in each of the 36 cases above, and below it on average.

**Not built.** Tables for the CPU reference `NativePotential` and for the
trainer. A tolerance below 1e-14 in float64, which a net as smooth as an
untrained one would allow. The two things the section below leaves for
se_e3: the small download of the neighbor counts in every evaluation, and
going through the pairs of an atom by piece.

Files: `hap-tables-against-nets-rtx4090-2026-11-18.json`,
`tables-of-every-model-rtx4090-2026-11-18.json`,
`hap-eval-tables-before-and-after-rtx4090-2026-11-18.json`,
`hap-check-tables-rtx4090-2026-11-18.json` (and
`hap-check-tables-of-one-step-rtx4090-2026-11-18.json`, the build before),
`omnimd-gpu-tables-rtx4090-2026-11-18.csv`,
`omnimd-gpu-se-r-tables-rtx4090-2026-11-18.csv`,
`omnimd-gpu-hybrid-tables-rtx4090-2026-11-18.csv`.

# Tables for the embedding nets of se_e3, 2026-11-18

`--compress` (`compress_min_distance` in the engine) now gives the nets of
an se_e3 descriptor tables too, alone or in a hybrid, where they kept their
networks before. They are not DeePMD-kit's kind of table: their pieces are
of uneven length, each within a tolerance of its net, and the kernels read
them where they read rows of embedding values before. What they are and
how they are made is in
[`native/README.md`](../../native/README.md#embedding-tables).

**Why not a table of one step.** These nets take θ, the product of the
normalized directions of two neighbors. For the HAP model trained on
2026-11-17 (se_e3 to 4 Å) θ spans ±1,400 for neighbors from 0.9 Å, and the
first layers of its nets have weights up to 4.5: a net turns within a
hundredth of a unit of θ where its data is. Quintic tables with a knot
every step of θ over that range, against the nets at 20,000 random θ, the
worst of the fifteen nets
([`se_e3_uniform_tables.py`](../se_e3_uniform_tables.py)):

| step | value off by (of the largest value) | slope off by (of the largest slope) | all nets, float32 |
|---:|---:|---:|---:|
| 0.1 (DeePMD-kit's for this descriptor) | 2.4e-2 | 2.7e-1 | 404 MB |
| 0.05 | 2.2e-3 | 9.1e-2 | 808 MB |
| 0.02 | 3.5e-4 | 1.2e-2 | 2.0 GB |
| 0.01 | 9.8e-6 | 7.3e-5 | 4.0 GB |

The tables in pieces of uneven length for the same nets: 4,092 pieces in
4.1 MiB in float32 (every piece within 1.5e-8 of the largest value of its
net at the three places it is checked at) and 26,966 pieces in 50 MiB in
float64 (within 1e-13 there), made in 0.1 s.

**Against the nets.** The 83 frames of the HAP sealed test (largest force
component 6.1 eV/Å), `--compress 0.5`, four models of each kind, the
largest difference from the same model with its exact nets:

| models | precision | energy (eV/atom) | force (eV/Å) | virial (eV) | tables |
|---|---|---:|---:|---:|---|
| se_e3 to 4 Å | float64 | 1.8e-13 | 1.6e-10 | 6.4e-10 | 26,966 pieces, 50 MiB |
| se_e3 to 4 Å | float32 | 2.1e-7 | 1.4e-5 | 1.4e-4 | 4,092 pieces, 4.1 MiB |
| se_e2_a to 6 Å with se_e3 to 4 Å | float64 | 3.2e-12 | 2.1e-8 | 6.3e-8 | 433 MiB, 40 of them se_e3's |
| the earlier hybrid | float64 | 1.5e-11 | 1.9e-7 | 9.3e-7 | 147 MiB |
| se_e2_a to 6 Å, trained by omniMD | float64 | 2.3e-11 | 2.2e-7 | 8.1e-7 | 392 MiB |
| se_e2_a to 6 Å, the pipeline's models of iteration 4 (DeePMD-kit) | float64 | 8.4e-10 | 3.9e-6 | 2.0e-5 | 393 MiB |

- In float32 the tables are no further from the float64 nets than the
  float32 nets are: 9.5e-6 eV/Å against 8.5e-6 for se_e3 alone, and 8.0e-6
  to 9.7e-6 against 5.2e-6 to 8.9e-6 for the other four kinds.
- The last two rows have no se_e3: they are the tables of one step that
  se_e2_a has had all along, measured here for the first time on trained
  models. They follow a smooth net to rounding level (the untrained water
  models below) and a trained one to 1e-7 or 1e-6 of a force; half the step
  takes one of the pipeline's models from 2.4e-6 to 1.4e-7 eV/Å and a
  quarter to 2.8e-9. In a hybrid they are what the difference from the
  nets comes from. Tables in pieces of uneven length for these nets as
  well would be smaller and closer; that was not built.
- No frame left the tables. A frame that does is evaluated with the nets
  (the shortest distance in these frames is 0.890 Å; the tables of se_e3
  reach to a fifth of the 0.5 Å asked for).

**Speed on the HAP frames.** The fully trained models of 2026-11-17 on
three frames of the sealed test, microseconds for energy, forces and
virial, the least of four alternated rounds of `--bench 3000`:

| frame | precision | embedding | se_e2_a to 6 Å | with se_e3 to 4 Å | the earlier hybrid | se_e3 to 4 Å |
|---|---|---|---:|---:|---:|---:|
| 88 atoms | float32 | nets | 209 | 332 | 210 | 204 |
| 88 atoms | float32 | tables | 183 | 284 | 197 | 175 |
| 88 atoms | float64 | nets | 737 | 1,238 | 394 | 596 |
| 88 atoms | float64 | tables | 448 | 604 | 254 | 267 |
| 169 atoms | float32 | nets | 265 | 444 | 225 | 281 |
| 169 atoms | float32 | tables | 224 | 344 | 219 | 219 |
| 169 atoms | float64 | nets | 1,264 | 2,132 | 455 | 1,048 |
| 169 atoms | float64 | tables | 768 | 963 | 293 | 388 |
| 224 atoms | float32 | nets | 301 | 526 | 260 | 329 |
| 224 atoms | float32 | tables | 244 | 357 | 231 | 242 |
| 224 atoms | float64 | nets | 1,539 | 2,769 | 635 | 1,403 |
| 224 atoms | float64 | tables | 804 | 1,025 | 333 | 439 |

- The pipeline's descriptor with the three-body one beside it (the model
  whose force error is 8 to 9 percent lower) takes 0.28 to 0.36 ms in
  float32 with tables, 1.5 times the pipeline's own model with tables
  (0.18 to 0.24 ms), and 1.3 times in float64 (0.60 to 1.03 against 0.45
  to 0.80 ms). With tables for its se_e2_a descriptor alone, as the build
  before had them, the same model took 0.32, 0.41 and 0.48 ms in float32
  and 0.95, 1.67 and 2.06 in float64 in the same session: the tables of
  se_e3 take 10 to 27 percent off that in float32 and 37 to 50 percent in
  float64.
- This corrects the section below, which put the cost of the second
  descriptor at 1.6 to 2.0 times an evaluation and named the missing
  tables beside it. In float32 the two models were 0.13 to 0.24 ms apart
  with tables for se_e2_a alone and are 0.10 to 0.12 with tables for both:
  the nets of the three-body descriptor were a quarter of the difference at
  88 atoms and half at 224, and the rest is its other stages (the rows of
  its pairs, with a small download of the neighbor counts in every
  evaluation, its components, its two force kernels). In float64 the nets
  were most of it.
- se_e3 alone: 1.2 to 1.4 times faster in float32, 2.2 to 3.2 times in
  float64. All numbers of this table are from one session; the same build
  measured some 9% lower without tables on 2026-11-17 than it does today
  (the build before and this one are within 1% of each other on the nets
  today), so they are not to be set against that day's.

**Speed on the water benchmark** (untrained models, ms per evaluation, the
faster of two runs, `bench_omnimd_gpu.py`). se_e3 alone, to 6 Å with `sel`
[46, 92] and embedding [10, 20, 40], 3,600 pairs of neighbors an atom.
DeePMD-kit: LAMMPS with its exact nets, 2026-11-15; its own tables for this
descriptor do not reproduce its model (the section of 2026-11-16 below), so
there is no DeePMD-kit column for tables:

| atoms | precision | DeePMD-kit, nets | omniMD, nets | omniMD, tables | chunks |
|---:|---|---:|---:|---:|---|
| 192 | fp64 | 92.3 | 9.76 | 1.25 | 1 |
| 1,536 | fp64 | 6,494 | 73.9 | 7.11 | 1 |
| 12,288 | fp64 | out of memory | 590 | 53.2 | 5, with tables 1 |
| 98,304 | fp64 | error | 4,693 | 425 | 39, with tables 2 |
| 192 | fp32 | 28.8 | 2.05 | 0.485 | 1 |
| 1,536 | fp32 | 219 | 14.1 | 2.50 | 1 |
| 12,288 | fp32 | error | 110 | 19.1 | 3, with tables 1 |
| 98,304 | fp32 | error | 875 | 153 | 20, with tables 1 |

The hybrid of se_e2_a to 6 Å and se_e3 to 4 Å (`sel` [16, 32]), now with
tables for both descriptors (DeePMD-kit with the atoms held, 2026-11-16):

| atoms | precision | DeePMD-kit, nets | omniMD, nets | omniMD, tables |
|---:|---|---:|---:|---:|
| 192 | fp64 | 25.2 | 2.37 | 1.00 |
| 1,536 | fp64 | 142 | 16.4 | 5.89 |
| 12,288 | fp64 | no result | 129 | 44.0 |
| 98,304 | fp64 | error | 1,026 | 348 |
| 192 | fp32 | 14.1 | 0.506 | 0.350 |
| 1,536 | fp32 | 42.5 | 2.92 | 1.33 |
| 12,288 | fp32 | no result | 20.2 | 8.16 |
| 98,304 | fp32 | error | 161 | 67.8 |

- With tables the float64 result of se_e3 at 192 atoms is DeePMD-kit's
  uncompressed model (CPU, float64) within 9.5e-15 eV per atom, 6.8e-14
  eV/Å and 4.1e-13 eV of virial, the hybrid's within 2.8e-13 eV/Å at 192
  and 1,536 atoms; float32 with tables is 9.1e-9 eV/Å from it, as float32
  with nets is (9.2e-9). At the larger sizes the tables are within 6.8e-14
  eV/Å (se_e3) and 2.8e-13 (hybrid) of omniMD's float64 nets.
- se_e3 with tables is 4.2 to 5.8 times faster than with nets in float32
  and 7.8 to 11.1 times in float64; at 192 atoms in float32 59 times
  faster than DeePMD-kit's exact nets in LAMMPS, where most of a LAMMPS
  step does not grow with the atoms.
- A pair takes 16 bytes with tables in float32 where it took 336 with its
  embedding rows, so 98,304 atoms (350 million pairs) are one chunk
  instead of twenty.
- Where the time goes at 192 atoms (stage times, each with a
  synchronization). Float32, 2.12 ms with nets: embedding nets 1.12,
  forces 0.37, descriptor 0.25. With tables 0.49 ms: descriptor 0.14,
  forces 0.11, rows of the pairs 0.10, neighbor search 0.07, fitting 0.07.
  Float64, 9.72 ms with nets: embedding nets 8.08. With tables 1.24 ms:
  forces 0.47, descriptor 0.42.

**How the kernels are laid out.** A first version put the tables where the
nets were: a kernel wrote the values and slopes of every pair, and the
descriptor and force kernels read them as before (192 water atoms: 1.22 ms
in float32, 3.70 in float64). Reading the pieces in those kernels instead,
with no rows stored, was faster in float32 (0.81 ms) and slower in float64
(4.22): in double precision the time went with the number of instructions
the warps issued, whatever the number of lanes at work in one, and a warp
for a row has most lanes idle most of the time. With a thread for a row
the same work took 1.25 ms in float64 and 0.49 in float32. The components
keep a warp for a row in float32, which is faster for frames of a few
hundred pairs an atom. The measurements are with the kernels in
`native/src/gpu_model.rs` and the rule in
[`gpu/README.md`](../../gpu/README.md).

**Tests.** `native/src/adaptive_table.rs` and `native/src/network.rs`
(run in CI): tables against nets at 40,000 points each, spread over the
range and packed near zero, for nets that turn within a fraction of a unit
and over hundreds; a net whose feature lies between all points a piece is
checked at (two units of a second layer with a gain of a thousand: a
builder that compared values alone keeps one piece that is zero
everywhere); every activation, residual and time step; that pieces meet in
value and slope and that the cells name every piece and no other, with
cells that lie within a piece and cells that hold several; the lookup in
float32
throughout; a net too fast for float32; a net whose own rounding is above
the tolerance; the bound on that rounding against what cancelling terms
lose. `gpu/tests/device.rs`: the lookup on the device against a table laid
out by hand whose quintics say which piece was read, to the bit, in both
precisions, with inputs at the ends of pieces and cells, at zero of either
sign, denormal, at the last float inside and outside. `native/tests/
gpu_parity.rs`: se_e3 with tables against the CPU reference in chunks by
atoms and by rows, in batches, in committees whose members have ranges of
their own, for atoms without a pair, with embeddings of 40, 136 and 200
outputs, in float32; a pair of atoms just inside and just outside the end
of the tables, and a batch with one frame outside, which alone goes back to
the nets; a coarse step that is visibly worse; a net that float32 cannot
tabulate, refused with its place while the potential goes on with its
nets; hybrids with tables for every descriptor, each shown to be in use.
`engine/tests/se_e3.rs`: an NVE run with tables follows the CPU run within
1e-9 eV.

A mutation round on the builder, the bounds on movement and rounding, the
lookup, the range and the nets of a descriptor's tables, the kernels that
read them and the host side had 72 mutants. 69 were caught by the tests as
first written, and three showed gaps that now have checks: the range the
movement of the units is bounded over on the negative side of zero, that a
chunk holds more pairs with tables, and the allowance for the rounding of a
net. The third did more than add a check. Its test net had a weight of few
bits, whose products with the places the builder looks at are exact, so the
rounding never showed there; with a weight of all its bits the builder
halved down to the last bit of θ and failed, because what the values at the
ends of a piece are off by shows in its slope the more, the narrower the
piece is. The allowance now covers that, with a mutant of its own. After
that correction the 35 mutants of the builder and of the bounds were run
again on the final code (the other 38, of the lookup, the kernels and the
host side, are in files that did not change after their run). One of them
was no longer caught: it adds pieces that no cell names, which leaves a
table right and only larger, and it had been caught by a limit on the
number of pieces that the corrected builder no longer reaches. A check that
the cells of a table name every one of its pieces catches it now. Four gaps
in all, then, and all 73 mutants are caught. Locally: workspace 233, engine with `native-gpu` 93, GPU
crates 182, each in release and debug; `cargo fmt --check` clean; the
legacy `cuda` features compile. The GPU suites do not run in CI.

**A change for hybrids.** `--compress` gives a hybrid tables for every
descriptor or for none: when a net of an se_e3 descriptor cannot be
tabulated (it turns faster than the precision of θ can follow) the request
is refused and the potential keeps all its networks, where before this
change the two-body descriptors of such a hybrid would have had their
tables. None of the twelve trained models here (three kinds with se_e3,
four seeds) is refused, in float32 or in float64.

**Not built.** Tables in pieces of uneven length for the nets of se_e2_a
and se_e2_r (see above: theirs are eight times larger and a thousand times
less close on these models). The small download of the neighbor counts
that an se_e3 descriptor makes in every evaluation, which a frame of a
hundred atoms feels. Going through the pairs of an atom by piece, so that
the outputs of a piece are worked out once for all its pairs. The trainer
does not use tables.

Files: `hap-se-e3-uniform-tables-2026-11-18.json`,
`hap-se-e3-tables-against-nets-rtx4090-2026-11-18.json`,
`hap-eval-se-e3-tables-rtx4090-2026-11-18.json`,
`omnimd-gpu-se-e3-tables-rtx4090-2026-11-18.csv` (and `-r2`),
`omnimd-gpu-hybrid-e3-tables-rtx4090-2026-11-18.csv` (and `-r2`).

# Training se_e3, 2026-11-17

`omnimd-native-gpu-train` trains the three-body descriptor se_e3 (`se_at`,
`se_a_3be`), alone or in a hybrid: with this the trainer has every
descriptor a native model can have. A request writes it as a DeePMD input
script does. Its embedding nets take the pairs of every atom's neighbors,
one net for a pair of neighbor types in either order; the pairs, the
descriptor and the forces come from the kernels of the inference path, the
tangent and the reverse pass are the trainer's. Contract, checks and the
full tables are in [`native/GPU_TRAINING.md`](../../native/GPU_TRAINING.md).

All runs below: the 171 frames of the HAP pipeline's iteration-0 training
(54 to 224 atoms, five types), one frame per step, the pipeline's schedule
(learning rate 1e-3 to 3e-8, energy and force terms), scored on its 83
sealed-test frames. Three models:

- **se_e3 to 4 Å**: `sel` [16, 8, 20, 24, 8] (room for every neighbor of
  these frames), the embedding sizes DeePMD-kit's input has by default for
  this descriptor, [10, 20, 40], fitting nets [240, 240, 240]. Its frames
  have 28,000 pairs on average and 70,000 at most.
- **se_e2_a to 6 Å with se_e3 to 4 Å**: the pipeline's descriptor with the
  one above beside it.
- **The earlier hybrid**: the architecture of the HAP project's models of
  October 2026 (`results/t2-fit-diagnostic-20261014/model-architecture.json`
  there): se_e2_a to 5.0 Å with [16, 32, 64] and 8 axis neurons, se_e3 to
  3.2 Å with [8, 16, 32], fitting [64, 64], narrow smoothing ranges and
  slots that are short on these frames (in 13,000 and 2,200 of 99,370
  selections of an atom and a neighbor type). Only the architecture is
  theirs: that diagnostic fitted eight frames with LBFGS and is not
  reproduced here.

The pipeline marks its models as not production-qualified.

**The same step as DeePMD-kit.** omniMD was given DeePMD-kit's initial
model and the frames in the order DeePMD-kit took them in a run of 4,000
steps, in float64 ([`bench/deepmd_replay.py`](../deepmd_replay.py)):

| | nets of se_e2_a | nets of se_e3 | fitting nets | sealed test, both models |
|---|---:|---:|---:|---|
| se_e3 to 4 Å: moved by DeePMD-kit | | 1.8e-2 | 1.0e-2 | |
| se_e3 to 4 Å: omniMD away from DeePMD-kit | | 9.4e-11 | 6.7e-11 | 0.495201 eV/Å, 66.5594 meV/atom |
| the earlier hybrid: moved by DeePMD-kit | 1.6e-2 | 2.0e-2 | 1.6e-2 | |
| the earlier hybrid: omniMD away from DeePMD-kit | 3.4e-8 | 4.5e-8 | 3.3e-8 | 0.622925 eV/Å; 178.7625 and 178.7623 meV/atom |

(Mean absolute difference of the trained numbers; each net of se_e3
counted once.) Both follow DeePMD-kit's displayed errors to the three
digits it prints. The hybrid is three hundred times further off because of
the run, not the step: a change of DeePMD-kit's initial model by one part in
1e11 has grown 2.2 times at the end of the first run and 2,000 times at the
end of the second (the same for one part in 1e9), so both distances are
what a difference of 2e-11 to 4e-11 at the start would leave. Two replays
of each run end the same distance from DeePMD-kit in every printed digit.
This adds to what the replay of the hybrid of se_e2_a and se_e2_r (the
section below) had covered: the gradient through se_e3, alone and in a
hybrid, through se_e2_a with a net per pair of types, and lists and
descriptors that drop neighbors. The virial term was off here too.

**Speed.** One request, steps per second, the best of three alternated
rounds (20,000 steps in float32, 6,000 in float64); DeePMD-kit 3.1.3
(PyTorch backend, float64, 2,000 steps) on the same requests:

| model | parameters | omniMD float32 | omniMD float64 | DeePMD-kit float64 |
|---|---:|---:|---:|---:|
| se_e2_a to 6 Å, a net per pair of types | 2,664,455 | 535 | 245 | 10.4 (2026-11-13) |
| se_e3 to 4 Å | 647,405 | 1,293 | 355 | 19.3 |
| se_e2_a to 6 Å with se_e3 to 4 Å | 2,728,655 | 414 | 160 | 7.04 |
| the earlier hybrid | 273,605 | 1,486 | 647 | 7.75 |

- omniMD trains the three 18, 23 and 83 times faster than DeePMD-kit with
  float64 networks, and 67, 59 and 192 times with float32 ones.
- Four requests at once in float32 run at 406, 121 and 538 steps/s each.
- A float32 step of se_e3 alone takes 0.96 ms with every stage timed, the
  reverse pass of its embedding nets 0.21 of it. That its rows come in a
  run for every atom and pair of types costs nothing: with all atoms as
  one type, where the rows of the one net are a single run, that pass
  takes 0.210 ms against 0.211.
- The inference path changed with this (the rows of an atom's pairs go by
  the pair of neighbor types; the force kernel is two kernels) and is no
  slower: se_e3 alone 2.31 and 2.30 ms before and after at 192 atoms in
  float32, 124.3 and 124.4 at 12,288; the hybrid of se_e2_a with se_e3
  0.594 and 0.566, 24.0 and 22.8.

**The full schedule: is the three-body descriptor worth it on this data?**
300,000 steps, float32 networks, four seeds at once. Smallest and largest
of the four models over all 83 frames (se_e2_a to 6 Å: the run of
2026-11-10, the same requests without the three-body descriptor, by the
build of that day; se_e2_a to 4 Å: the morning of 2026-11-17; both scored
again with the others):

| model | parameters | force RMSE (eV/Å) | energy RMSE (meV/atom) |
|---|---:|---:|---:|
| se_e2_a to 6 Å (the pipeline's model) | 2,664,455 | 0.0698 to 0.0723 | 1.64 to 1.78 |
| se_e2_a to 6 Å with se_e3 to 4 Å | 2,728,655 | 0.0641 to 0.0659 | 1.52 to 1.71 |
| the earlier hybrid | 273,605 | 0.0933 to 0.0949 | 1.28 to 1.38 |
| se_e2_a to 4 Å alone | 2,664,455 | 0.0947 to 0.0961 | 1.88 to 2.11 |
| se_e3 to 4 Å alone | 647,405 | 0.1282 to 0.1352 | 2.00 to 2.46 |

- Beside the pipeline's se_e2_a the three-body descriptor takes 8 to 9
  percent off the force error: each of its four models is below each of
  the four without it, and by system its four lie below the others in five
  of the eight, lower with overlap in two, the same in one. The energies
  are a little lower overall, with ranges that overlap.
- It costs 23 percent of the training speed and 1.6 to 2.0 times the time
  of an evaluation (0.30 to 0.48 ms at 88 to 224 atoms in float32 against
  0.19 to 0.28; 0.29 to 0.44 against 0.17 to 0.22 with embedding tables,
  which se_e3 does not have). (It has them since 2026-11-18, and with
  tables for both the factor is 1.5 in float32 and 1.3 in float64; the
  section above also says what the difference is made of.)
- The earlier hybrid, with a tenth of the parameters, has the force error
  of se_e2_a to 4 Å alone and the lowest energy error of the five; it
  trains 2.8 times faster than the pipeline's model and evaluates as fast
  in float32. se_e3 to 4 Å alone is not enough for this data.
- DeePMD-kit was not run on the full schedule (4.3 and 11.8 hours a model
  at its measured rates). Four seeds each; nothing here is a statement
  about the physics.

Files: `hap-train-speed-se-e3-rtx4090-2026-11-17.json`,
`hap-train-se-e3-replay-deepmd-...`, `hap-train-ensemble-se-e3-float32-omnimd-...`,
`hap-eval-se-e3-models-...`. The full runs shared the card with the test
suites for most of their time, so their own times are not rates.

# Training hybrids, 2026-11-17

`omnimd-native-gpu-train` trains a hybrid of se_e2_a and se_e2_r
descriptors: each descriptor of the list with its own cutoffs, `sel`, nets
and statistics, the fitting nets on the components of all of them, one
neighbor list for all as in the inference path. A request writes it as a
DeePMD input script does (`{"type": "hybrid", "list": [...]}`). (A model
with an se_e3 descriptor had no trainer yet that morning; see above.)
Contract, checks and the full tables are in
[`native/GPU_TRAINING.md`](../../native/GPU_TRAINING.md).

All runs below: the 171 frames of the HAP pipeline's iteration-0 training
(54 to 224 atoms, five types), one frame per step, the pipeline's networks
(embedding [25, 50, 100], 16 axis neurons, fitting [240, 240, 240]) and
schedule (learning rate 1e-3 to 3e-8, energy and force terms), scored on
its 83 sealed-test frames. The hybrid is se_e2_a of the neighbors within
4 Å (`sel` [16, 8, 20, 24, 8]) with se_e2_r of those within 6 Å
([44, 16, 60, 72, 20]): this comparison's own choice, not an example of
DeePMD-kit's. The pipeline marks its models as not production-qualified.

**The same step as DeePMD-kit.** omniMD was given DeePMD-kit's initial
hybrid model and the frames in the order DeePMD-kit took them in a run of
4,000 steps (its sampler's record), with that run's schedule
([`bench/deepmd_replay.py`](../deepmd_replay.py)). It arrives at
DeePMD-kit's model: the embedding nets 1.6e-10 and 4.3e-10 away on average
and the fitting nets 3.2e-10, where DeePMD-kit had moved them by 1.3e-2 to
1.8e-2; the same errors at every step DeePMD-kit displayed, in the three
digits it prints; 0.391268 eV/Å and 45.5012 meV/atom on the sealed test for
both. For what that run has, runs of the two trainers therefore differ by
their random numbers only, the initial networks and the order of the
frames: the energy and force terms with prefactors that follow the learning
rate, a net per neighbor type in both descriptors, Adam and the stepped
schedule, float64, one frame a step. The virial term (off in that request)
and nets per pair of types were not replayed; they rest on finite
differences of omniMD's own loss.

**Speed.** One request, steps per second, the best of three alternated
rounds (20,000 steps in float32, 6,000 in float64); DeePMD-kit 3.1.3
(PyTorch backend, float64, 2,000 steps) on the same request:

| descriptor, embedding nets | parameters | omniMD float32 | omniMD float64 | DeePMD-kit float64 |
|---|---:|---:|---:|---:|
| se_e2_a to 6 Å, a net per pair of types | 2,664,455 | 536 | 249 | 10.4 (2026-11-13) |
| se_e2_a to 6 Å, a net per neighbor type | 2,535,455 | 549 | 250 | 38.8 (2026-11-13) |
| se_e2_r to 6 Å, a net per neighbor type | 735,455 | 1,236 | 434 | 41.3 (2026-11-13) |
| hybrid, the angular descriptor with a net per pair | 2,816,705 | 469 | 216 | |
| hybrid, a net per neighbor type in both | 2,687,705 | 471 | 220 | 27.8 |

- The hybrid trains 17 times faster than DeePMD-kit with float32 networks
  and 7.9 times with float64 ones. Four requests at once run at 149 steps/s
  each.
- It trains 12 to 14 percent slower than se_e2_a to 6 Å, not faster: the
  radial descriptor has that model's slots and nets of the same size, the
  angular one comes on top. A float32 step takes 2.32 ms against 2.04 with
  every stage timed.
- The trainer was laid out by descriptors for this (a model of one
  descriptor is a list of one). Before and after, alternated: se_e2_a 534
  and 537 steps/s in float32 and 246 and 249 in float64, se_e2_r 1,237 and
  1,239 and 436 and 432.

**Against DeePMD-kit, 20,000 steps of the same request.** A net per
neighbor type in both descriptors, four seeds (11 to 14) each, fresh
networks, each trainer's own statistics. Smallest and largest of the four
models over all 83 frames:

| | omniMD float64 | omniMD float32 | DeePMD-kit float64 |
|---|---:|---:|---:|
| force RMSE (eV/Å) | 0.1520 to 0.1714 | 0.1531 to 0.1720 | 0.1401 to 0.1725 |
| energy RMSE (meV/atom) | 8.48 to 16.99 | 10.34 to 15.34 | 7.28 to 11.27 |

- The ranges overlap, in every system as well. DeePMD-kit's four are
  0.140, 0.145, 0.149 and 0.173; eight more omniMD seeds give 0.148 to
  0.166.
- The spread is the schedule's: 20,000 steps stop far from converged, 5,000
  of them at the first learning rate. From one initial model (DeePMD-kit's
  of seed 11), in float32, omniMD's shuffled epochs give 0.155 to 0.166
  (nine training seeds), eight frame sequences drawn by DeePMD-kit's rule
  0.152 to 0.162 and four of independent draws 0.153 to 0.158. DeePMD-kit
  draws a system for every step and is close to independent draws (a frame
  comes again within 20 steps in 9 percent of the cases; 116 different
  frames in 171 steps), where omniMD goes through all frames before one
  comes again; for the result it made no difference here.
- The same frames in the same order do not give the same model twice
  either: DeePMD-kit reached 0.1401 from that initial model with its
  sequence of seed 11, and three replays of that run in omniMD end at
  0.1405, 0.1444 and 0.1478. They follow DeePMD-kit's errors to three
  digits for a thousand steps and then drift: the long stretch at 1e-3
  amplifies the last digits.
- So this comparison cannot tell a difference of a few percent between the
  trainers from none; the replay above can, and finds none. The full
  schedule was not run with DeePMD-kit (three hours a model).
- `omnimd-native-gpu-test` gives `dp test`'s errors of DeePMD-kit's four
  models in all eight systems to the seven digits `dp test` prints.

**The full schedule: is the hybrid worth it on this data?** 300,000 steps,
float32 networks, four seeds at once. Smallest and largest of the four
models over all 83 frames:

| model | force RMSE (eV/Å) | energy RMSE (meV/atom) |
|---|---:|---:|
| se_e2_a to 6 Å (the pipeline's model) | 0.0698 to 0.0723 | 1.64 to 1.78 |
| hybrid, the angular descriptor with a net per pair | 0.0720 to 0.0745 | 1.39 to 1.63 |
| hybrid, a net per neighbor type in both | 0.0737 to 0.0746 | 1.40 to 1.62 |
| se_e2_a to 4 Å alone | 0.0947 to 0.0961 | 1.88 to 2.11 |
| se_e2_r to 6 Å alone | 0.1527 to 0.1574 | 2.72 to 3.75 |

- The radial descriptor to 6 Å takes about a quarter off the force error of
  the angular one to 4 Å and brings it to 3 percent above the angular
  descriptor to 6 Å, which has the lower force error in every system but
  the wet interface. In the energies the hybrid is lower overall, by
  portlandite and lime, and higher in five of the other six systems.
- It buys nothing over se_e2_a to 6 Å here: about its accuracy, for 12 to
  14 percent more time to train and no less to evaluate (see the hybrid
  section below).

Files: `hap-train-speed-hybrid-rtx4090-2026-11-17.json`,
`hap-train-hybrid-against-deepmd-...`, `hap-train-hybrid-replay-deepmd-...`
(the replays, the runs on other frame orders, statistics of the frame
sequences), `hap-train-ensemble-hybrid-float32-omnimd-...`,
`hap-test-deepmd-hybrid-by-omnimd-...`. DeePMD-kit's 20,000-step runs
shared the card with omniMD's, so their own times are not rates; one of
them ended with a device error at step 16,000 when a process beside it was
stopped, and was run again.

# Hybrid descriptors, 2026-11-16

A native model can have DeePMD-kit's `hybrid` descriptor: the components of
several se_e2_a, se_e2_r and se_e3 descriptors, one after the other, are the
input of the fitting nets. Each descriptor of the list has cutoffs, slots,
statistics and nets of its own. As in DeePMD-kit they read one neighbor
list, made with the largest of their cutoffs and for every type the most
slots any of them has: a descriptor has the nearest `sel[t]` of the list's
neighbors of type t in its own slots, and a neighbor at or beyond its own
cutoff is an empty slot to it. It is evaluated on the CPU and on the GPU
runtime (float64 or float32, batches of frames and committees of models,
with embedding tables for its se_e2_a and se_e2_r descriptors if asked) and
converted from DeePMD-kit 3.1.3 `.dp`/YAML by `convert_deepmd.py`. Inference
only on this day: every trainer refused it (the GPU trainer has trained
hybrids since 2026-11-17, those with an se_e3 descriptor included: the
sections above). Format
and formulas are in
[`native/README.md`](../../native/README.md#model-format-v1).

**Agreement with DeePMD-kit 3.1.3** (PyTorch backend, CPU, float64):

- A fixture of 27 atoms of three types under a hybrid of an se_e2_a, an
  se_e2_r and an se_e3 descriptor, no two with the same cutoff, smoothing
  radius, width, slots or statistics (`native/tools/make_hybrid_fixture.py`),
  periodic and without a cell. The CPU evaluation gives DeePMD's energy
  within 1.4e-14 eV, its forces within 4.1e-17 eV/Å (the largest force is
  0.016 eV/Å) and its virial within 2.2e-16 eV. The GPU runtime in float64
  gives the three within 7.1e-15 eV, 2.7e-15 eV/Å and 8.0e-15 eV, a second
  model included (largest force 1.2 eV/Å) whose slots are far below the
  neighbor counts, in the list and in every descriptor. There the result
  depends on which neighbors are kept, and the descriptors of a hybrid do not
  keep the ones each would select alone: the script counts 16, 22 and 18 of
  the 27 atoms for which the three descriptors have other neighbors than
  their own selection would give them.
- The water cases below at 192 and 1,536 atoms (largest force 0.037 and
  0.12 eV/Å: the models are untrained). The se_e2_a + se_e2_r model in
  float64: the same energy to the last digit and forces within 1e-16 eV/Å,
  5e-16 with tables; in float32 within 8.1e-9 eV per atom and 3.6e-8 eV/Å.
  The se_e2_a + se_e3 model: float64 within 9.5e-15 eV per atom and
  2.4e-16 eV/Å, float32 within 5.2e-9 eV per atom and 3.9e-8 eV/Å.

**Water benchmark with two hybrid models.** The sizes are this recipe's own
choice, not an example of DeePMD-kit's (`make_water_case.py --descriptor
hybrid` and `hybrid_e3`): fitting [240, 240, 240] on the components of both
descriptors, untrained, seeded weights, the boxes of the other water cases.
ms per energy, force and virial evaluation. DeePMD: LAMMPS `pair_style
deepmd`, loop time per step, once in NVE dynamics as in the tables of the
other descriptors and once with the atoms held in place (see below). omniMD:
`omnimd-native-gpu-eval` in process, the faster of two runs
(`omnimd-gpu-hybrid-rtx4090-2026-11-16.csv` and `-r2`, `...-hybrid-e3-...`;
the two differ by at most 6%, but for the first row of the first run, which
ran while a container of the run before was being stopped). The speed-up is
against DeePMD with the atoms held.

*Angular near the atom, radial further out*: se_e2_a to 4.0 Å with `sel`
[16, 32] and se_e2_r to 6.0 Å with [46, 92], both with embedding
[25, 50, 100] (1,700 components):

| atoms | precision | DeePMD NVE | DeePMD held | omniMD | speed-up | DeePMD held, tables | omniMD, tables | speed-up |
|---:|---|---:|---:|---:|---:|---:|---:|---:|
| 192 | fp64 | 14.5 | 14.3 | 1.74 | 8.2× | 11.5 | 0.89 | 13× |
| 1,536 | fp64 | 52.2 | 53.0 | 11.5 | 4.6× | 27.6 | 5.51 | 5.0× |
| 12,288 | fp64 | 370 | 359 | 90.1 | 4.0× | 156 | 41.8 | 3.7× |
| 98,304 | fp64 | error | error | 717 | | error | 333 | |
| 192 | fp32 | 11.4 | 12.3 | 0.38 | 32× | 10.1 | 0.31 | 33× |
| 1,536 | fp32 | 15.8 | 15.9 | 1.67 | 9.5× | 12.2 | 1.11 | 11× |
| 12,288 | fp32 | 89.9 | 83.0 | 10.6 | 7.8× | 36.4 | 6.85 | 5.3× |
| 98,304 | fp32 | error | error | 85.2 | | error | 55.0 | |

*Two-body with three-body*: the se_e2_a descriptor of the plain water model
(6.0 Å, [46, 92], embedding [25, 50, 100]) and se_e3 to 4.0 Å with [16, 32]
and embedding [10, 20, 40] (1,640 components), exact embedding nets on both
sides:

| atoms | precision | DeePMD NVE | DeePMD held | omniMD | speed-up |
|---:|---|---:|---:|---:|---:|
| 192 | fp64 | 25.4 | 25.2 | 2.66 | 9.5× |
| 1,536 | fp64 | 142 | 142 | 18.4 | 7.7× |
| 12,288 | fp64 | no result | no result | 143 | |
| 98,304 | fp64 | error | error | 1,137 | |
| 192 | fp32 | 13.9 | 14.1 | 0.59 | 24× |
| 1,536 | fp32 | 42.1 | 42.5 | 3.36 | 13× |
| 12,288 | fp32 | no result | no result | 23.4 | |
| 98,304 | fp32 | error | error | 186 | |

- **Why the atoms are held.** The benchmark models are untrained and have no
  repulsion. In NVE dynamics the atoms fall into each other after some tens
  to hundreds of femtoseconds, and the steps after that are not steps of the
  benchmark's water. The uncompressed hybrid heats from 300 K to 2,800 K in
  the 0.5 ps of the 192-atom run, with a total energy that is kept for the
  first twenty steps and rises afterwards; its loop time is still that of
  the frames held in place within 9%. omniMD's own NVE run of the same
  model heats the same way (2,682 K after the 1,000 steps, LAMMPS 2,694 K):
  it is the model, and the step is too long for atoms that close. The
  compressed hybrid does not survive it: 81,500 K at 1,536 atoms, and at
  12,288 atoms in float64 2,597 ms a step at 2,850 K, against 195 ms a step
  in the first twenty steps of the same run; the float32 run that followed
  had the card's 24 GB full and was stopped by hand after eight minutes
  (`deepmd-3.1.3-lammps-hybrid-compressed-2026-11-16.csv`, kept as a record
  of that). So DeePMD was timed again with a time step of 1e-6 fs
  (`bench_deepmd.py --held`), in which nothing moves: every step evaluates
  the frame omniMD evaluates. LAMMPS then never rebuilds its neighbor list;
  omniMD searches the neighbors at every evaluation. The logs of the held
  runs were read: 300 K throughout, no neighbor list rebuilt, and an energy
  that stays at the value of the uncompressed model's first step, for the
  compressed model as well (the Python reference, -9975.2494 eV at 192
  atoms).
- The tables of the other descriptors (below) have DeePMD's NVE times. The
  same check for them (`deepmd-3.1.3-lammps-se-e2-a-held-2026-11-16.csv`,
  `-compressed-held`, `-se-e2-r-held`, `-se-e3-held` at 192 atoms): with the
  atoms held DeePMD takes 0.83 to 1.28 times what those tables record, 1.1
  times in the median of twenty rows. Those runs were not slowed by their
  dynamics, and the tables stand.
- At 192 atoms most of DeePMD's step in LAMMPS is a cost that does not grow
  with the atoms (float32: 12.3 ms at 192 atoms, 15.9 ms at 1,536), which
  the in-process evaluator does not have. The multiples of 24 to 33 there
  say that; those at 12,288 atoms (4 to 8) say more about the arithmetic.
- DeePMD-kit's compressed model of the first hybrid is its uncompressed
  model (the same energy, forces within 9e-16 eV/Å on the 192-atom frame, on
  the GPU and on the CPU), so its tables are a baseline. Its compressed
  model of the second hybrid is not: 0.028 eV per atom and 0.23 eV/Å off on
  the GPU in float64, not a number in float32, 0.023 eV per atom off on the
  CPU. That is the se_e3 part again (see the section below), so the second
  table has the exact nets on both sides. omniMD could give the se_e2_a
  descriptor of that model tables and leave the se_e3 nets; that was not
  timed.
- "No result": at 12,288 atoms DeePMD's second hybrid fills the card's
  memory (24.0 of 24.6 GB in use) and gives no result within the 300 s the
  script now allows a run; a first attempt had not finished its first step
  after ten minutes. On Windows such a run is not refused: the driver gives
  it system memory. At 98,304 atoms LAMMPS stops
  with a TorchScript error for both models, as for the other descriptors.
  omniMD takes the atoms in chunks sized from the free memory (two to five
  chunks at 98,304 atoms).
- Where omniMD's time goes, first hybrid in float32: at 192 atoms (0.38 ms)
  the embedding nets 0.12 ms, the fitting nets 0.10, the neighbors 0.08, the
  forces 0.07; at 12,288 atoms (10.6 ms) the embedding nets 5.7 ms, which
  tables bring to 1.6. The table of the list that the se_e2_a descriptor
  reads (its 48 slots of the list's 138) is in the time of the neighbors and
  does not show there: 0.745 ms at 12,288 atoms against 0.743 for the plain
  se_e2_a model.
- This hybrid is no cheaper than the plain se_e2_a model with all 138 slots
  in omniMD (float32, both timed by one script that evening: 0.38 against
  0.31 ms at 192 atoms, 10.6 against 8.7 ms at 12,288; with tables 0.30
  against 0.26 and 6.9 against 6.3): the radial descriptor has embedding
  nets of the same size on the same 138 slots, which is most of the cost of
  either, and the second descriptor adds its launches. In DeePMD-kit it is
  no cheaper either (float32, 12,288 atoms, atoms held: 83.0 against
  69.9 ms).

**How it is built.** The CPU reference computes every descriptor in two
steps, its components and the forces that dE/dD gives, so that a model of
one descriptor and a hybrid go the same way. On the device the potential is
a list of descriptors, each with its nets, statistics, slot tables and
kernels. The neighbors are searched once, with the cutoff and the slots of
the list. A descriptor whose slots or cutoff are not those of the list gets
a table of the list in its own layout from one small kernel (the first
`sel[t]` slots of every type, and no neighbor at or beyond its cutoff),
kept between evaluations; its kernels then run on that table as they run on
the list of a plain model. The descriptor kernels write their components
into one buffer at the descriptor's place among the components of all, the
fitting nets run once on that buffer, and the force kernels read their part
of dE/dD from it; all but the first add to the virial. Chunks of atoms are
common to all descriptors: one ends where its atoms are too many, or its
rows in one of the se_e3 descriptors. A model of one descriptor goes through
the same code as a list of one: for the three plain descriptors the new
build takes what the build before took, within 2.5% in every case of an
alternating comparison (192 to 12,288 atoms, float64, float32 and tables),
and within 0.3% in the two cases furthest apart when they were repeated
eight times.

**Tests.** `native/tests/hybrid.rs` (CPU, runs in CI): DeePMD-kit parity;
forces and all nine strain derivatives against finite differences; with
fitting nets of one linear layer, a hybrid against the sum of models that
have one of its descriptors each (the three kinds in two orders, two of one
kind, one descriptor twice, six descriptors), which sets what a descriptor
reads of the shared list against that descriptor's own search; one
descriptor in a list against that descriptor, bit for bit; the order of the
list; the cutoff of a descriptor against that of the list; a descriptor
with one neighbor more than slots; what the format refuses; the trainers'
refusals. `native/tests/gpu_parity.rs`: hybrids against the CPU reference
(the three kinds; a table of the list for one descriptor and for all; the
slots of the list with a shorter cutoff; a box narrower than the cutoff;
open with three types; embeddings wider than a warp and than a block; a
type without slots; descriptors of one kind and one twice; two se_e3
descriptors in chunks of 1 to 5,000 rows; an atom alone; frames of
different sizes in turn), against DeePMD-kit including the selection when
slots are short, the report of dropped neighbors (one too many, a type
without a slot, a short cutoff, together with atoms in one place), and
float32, batches, committees and tables. `engine/tests/hybrid.rs`: NVE
through the CLI on the CPU (the error of the total energy falls fourfold
when the step is halved) and on the GPU runtime (the CPU trajectory within
1e-10 Å; float32; with tables). A mutation round on the format, the CPU
reference, the kernel of the slot tables, the stride and the virial of
several descriptors, the host side and the committee checks had 70 mutants:
63 were caught by the tests as first written, five showed gaps that now
have checks (a descriptor with exactly one neighbor too many on the CPU;
atoms in one place where a descriptor drops neighbors, which the kernel
must add to the status of the search and not replace; three that only
changed which message a refused committee gets), and two did not compile
and were rewritten. All 70 are caught now. Locally: workspace 219, engine
with `native-gpu` 93, GPU crates 151, each in release and debug; `cargo
fmt --check` clean; the legacy `cuda` features compile. The GPU suites do
not run in CI.

**Not built.** Training of hybrids. Tables for an se_e3 descriptor, alone or
in a hybrid. The embedding nets of all descriptors of a hybrid in one
launch: each descriptor has its own launches.

# The se_e3 descriptor, 2026-11-16

A native model can have DeePMD-kit's three-body descriptor (`se_e3`, also
`se_at` and `se_a_3be`): every pair of an atom's neighbors gives the product
θ of their normalized directions to an embedding net of the pair of neighbor
types, and the descriptor is the sum of θ·G(θ) over the pairs. It is
evaluated on the CPU and on the GPU runtime (float64 or float32, batches of
frames and committees of models, with the exact embedding nets: there are no
tables for it) and converted from DeePMD-kit 3.1.3 `.dp`/YAML by
`convert_deepmd.py`. Inference only at this date: every trainer refused the
descriptor (the GPU trainer has it since 2026-11-17, the first section).
Format and formulas are in
[`native/README.md`](../../native/README.md#model-format-v1).

**Agreement with DeePMD-kit 3.1.3** (PyTorch backend, CPU, float64):

- A fixture of 27 atoms of three types, each type with a width of its own
  for the directions and with a radial mean and width that the descriptor
  must not read (`native/tools/make_se_e3_fixture.py`), periodic and without
  a cell. The CPU evaluation gives DeePMD's energy within 7.1e-15 eV, its
  forces within 9.5e-17 eV/Å (the largest force is 0.05 and 0.08 eV/Å) and
  its virial within 1.2e-15 eV. The GPU runtime in float64 gives the three
  within 7.1e-15 eV, 1.6e-15 eV/Å and 3.6e-15 eV, a second model included
  whose `sel` of [3, 4, 2] is far below the neighbors an atom has there (up
  to 9, 12 and 6 of the three types; largest force 0.8 eV/Å), so that the
  result depends on which neighbors are kept.
- The water case below at 192 atoms (largest force 0.027 eV/Å: the model is
  untrained): float64 within 9.5e-15 eV per atom and 5.6e-17 eV/Å, float32
  within 6.1e-9 eV per atom and 9.3e-9 eV/Å.

**Water benchmark with an se_e3 model**: the cutoff and `sel` of the other
water models (6.0 Å, [46, 92]), the embedding sizes DeePMD-kit's input has by
default for this descriptor ([10, 20, 40]), fitting [240, 240, 240] on the 40
embedding outputs; untrained, seeded weights (`make_water_case.py
--descriptor se_e3`). ms per energy, force and virial evaluation. DeePMD:
LAMMPS `pair_style deepmd`, NVE loop time per step, 2026-11-15
(`deepmd-3.1.3-lammps-se-e3-2026-11-15.csv`). omniMD: `omnimd-native-gpu-eval`
in process, the faster of two runs (`omnimd-gpu-se-e3-rtx4090-2026-11-16.csv`
and `-r2`; the two differ by up to 16% that night, the card was not quiet):

| atoms | precision | DeePMD | omniMD | speed-up |
|---:|---|---:|---:|---:|
| 192 | fp64 | 92.3 | 11.0 | 8.4× |
| 1,536 | fp64 | 6,494 | 86.3 | 75× |
| 12,288 | fp64 | out of memory | 659 | |
| 98,304 | fp64 | error | 5,263 | |
| 192 | fp32 | 28.8 | 2.33 | 12× |
| 1,536 | fp32 | 219 | 15.8 | 14× |
| 12,288 | fp32 | error | 121 | |
| 98,304 | fp32 | error | 994 | |

- The descriptor is of another order of cost than the two-body ones: an
  atom of this water has 84 neighbors on average and 3,559 pairs of them,
  each an evaluation of an embedding net, where se_e2_a has one for each of
  its 138 slots. DeePMD-kit evaluates the nets for all 14,812 pairs of slots
  of an atom, empty slots and both orders of a pair included; omniMD for the
  pairs of neighbors, each once: 4.2 times fewer evaluations in this water.
- DeePMD's float64 step at 1,536 atoms takes seventy times that at 192 for
  eight times the atoms. Probably the run no longer fits the card's own
  memory there (its memory use was not measured); from 12,288 atoms on
  LAMMPS stops with a TorchScript error (reported as out of memory for
  float64 at 12,288 atoms). As before, LAMMPS keeps a neighbor list for
  several steps and omniMD searches at every evaluation.
- A compressed DeePMD-kit model could not be timed: the model that the steps
  of `dp --pt compress` make of this one (`compress_deepmd.py`) is not the
  uncompressed model. On the 192-atom frame (Python API, GPU, float64) its
  energy is 0.012 eV per atom off and its forces up to 0.04 eV/Å, where the
  largest force is 0.027; two compressions with the same settings differ in
  the third decimal of the energy, another minimum distance or stride gives
  another result (0.013 and 0.028 eV per atom), and on the CPU the model
  returns NaN. In LAMMPS the NVE run heats from 305 K to 15,000 K within 200
  steps and loses atoms (192 atoms, float64) or LAMMPS aborts at the first
  evaluation (1,536 atoms); the one run that completed (192 atoms, float32,
  10.9 ms a step with a neighbor list at nearly every step) is not the time
  of a working model. The se_e2_a model compressed by the same script equals
  its uncompressed model within 3e-16 eV/Å on both devices. The rows are in
  `deepmd-3.1.3-lammps-se-e3-compressed-2026-11-16.csv`; the cause inside
  DeePMD-kit 3.1.3 was not looked for.
- omniMD lays the pairs out as rows of the embedding nets, the kernel the
  other descriptors use, and takes the atoms in chunks whose rows fit the
  device memory: 5 chunks at 12,288 atoms in float64 and 3 in float32, 39
  and 20 at 98,304. The rows of a frame are laid out from the number of
  neighbors every atom holds, which costs one small download per evaluation.
- Where the time goes (stage times with a synchronization after each). 192
  atoms, float32, 2.33 ms: embedding nets 1.17 ms, forces 0.41, descriptor
  0.27, the rows of the pairs 0.14, neighbor search 0.12 to 0.16, fitting
  0.14. 98,304 atoms, float32, 994 ms: embedding nets 671 ms, forces 198,
  descriptor 101, rows 35. In float64 the embedding nets are more than four
  fifths (192 atoms: 9.1 of 11.0 ms).
- The descriptor and force kernels read the embedding rows of an atom, and a
  warp waits for every row it reads. In their first version one or two
  warps (descriptor) and four with atomics on shared sums (forces) went
  through an atom's rows: 0.68 and 1.7 ms of then 3.9 ms at 192 atoms in
  float32. Now eight warps share the rows of the descriptor and thirty-two
  those of the forces, which gather their sums neighbor by neighbor without
  atomics: 0.27 and 0.41 ms. A thread per row was tried for the forces: as
  fast at 192 atoms, up to twice slower at 1,536 and more (its loads are
  scattered).
- Not built: tables for these nets (DeePMD-kit has them, with the result
  above), and kernels that contract the rows as they are made instead of
  storing them. At 1,536 atoms in float32 the embedding stage writes 1.7 GB
  of values and tangents, and the descriptor and force kernels, which only
  read them back, take 4.6 of the 15.8 ms.
- Through the engine, `run` takes such a model on the CPU and on the GPU
  runtime like any native model (tests `engine/tests/se_e3.rs`: the GPU run
  follows the CPU trajectory within 1e-10 Å over 60 steps, the error of the
  total energy falls about fourfold when the time step is halved, and a
  request for embedding tables is refused with the reason).

# Training se_e2_r, and one embedding net per neighbor type, 2026-11-13

`omnimd-native-gpu-train` trains the radial descriptor as well, and either
descriptor with one embedding net per neighbor type instead of one per pair
of types (DeePMD's `type_one_side`). Such a net is in the parameters once; a
native model carries the mark (`descriptor.type_one_side`), the converter
sets it for one-sided DeePMD models, and a continued run keeps the nets one.
What the trainer does and how it was checked is in
[`native/GPU_TRAINING.md`](../../native/GPU_TRAINING.md).

**Speed**, steps per second for one request on the 171 frames of the HAP
iteration-0 training (54 to 224 atoms, one frame per step), with the settings
of the comparison of 2026-11-10 below and the descriptor changed (`sel`
[44, 16, 60, 72, 20], embedding [25, 50, 100], fitting [240, 240, 240]).
omniMD: 20,000 steps in float32 and 6,000 in float64, three alternated
rounds that agree within one percent. DeePMD-kit 3.1.3: PyTorch backend,
float64, in its image on the same card with nothing else running, the
trainer's own average time per batch over 2,000 steps of the same request
(`deepmd_train.py`):

| descriptor, embedding nets | parameters | omniMD float32 | omniMD float64 | DeePMD-kit |
|---|---:|---:|---:|---:|
| se_e2_a, a net per pair of types | 2,664,455 | 544 | 252 | 10.4 |
| se_e2_a, a net per neighbor type | 2,535,455 | 555 | 254 | 38.8 |
| se_e2_r, a net per pair of types | 864,455 | 1,236 | 438 | not built |
| se_e2_r, a net per neighbor type | 735,455 | 1,246 | 443 | 41.3 |

- se_e2_r trains 2.3 times faster than se_e2_a in float32 and 1.7 times in
  float64: its fitting nets take 100 inputs instead of 1,600 and nothing
  angular is formed. A float32 step with every stage timed takes 0.98 ms
  against 2.00, and no stage stands out any more (fitting passes 0.14 and
  0.16, embedding nets 0.08 and their reverse pass with the gradients 0.18,
  descriptor 0.05 and its reverse pass 0.08, forces 0.06, tangent 0.05,
  optimizer 0.08, loss 0.05).
- Four requests at once in float32 run at 428 steps/s each for se_e2_r with
  a net per pair (1,713 in total, 39 percent more than one request alone),
  441 each with a net per neighbor type, and 152 each for se_e2_a (607 in
  total, 12 percent more). Four se_e2_r models of 300,000 steps took 11.4
  minutes that way (below).
- The trainer of se_e2_a is as fast as before this change: one request,
  alternated with the build of 2026-11-11, 546 against 548 steps/s in
  float32 and 253 against 254 in float64; four at once 152 against 133 (the
  older build's run overlapped the end of another for its first half
  minute). The se_e2_a ensemble of 2026-11-10 ran at 169 each on these
  frames, and the one-request table of that day, 604 and 289, is on 196
  frames with more of the small lime cell.
- omniMD's speed hardly depends on the number of embedding nets (2 percent),
  DeePMD-kit's does: with one net per neighbor type (5 nets instead of 25)
  its se_e2_a training is 3.7 times faster. The pipeline's models have a net
  per pair.
- Against DeePMD-kit on the same request: se_e2_r 11 times faster in float64
  and 30 times with float32 networks; se_e2_a with a net per neighbor type
  6.5 and 14 times; se_e2_a with a net per pair 24 and 52 times.
- The first row is the model of the 2026-11-10 comparison. DeePMD-kit's 10.4
  steps/s stand against 12.3 in the pipeline's record of its own training;
  its thread and allocator settings (the pipeline's, or none) made no
  difference to the se_e2_r run, 0.0242 s per batch both times.
- "Not built": DeePMD-kit 3.1.3's PyTorch backend gives se_e2_r one net per
  neighbor type whatever `type_one_side` says (its input default is false).
  omniMD builds what the key says and prints a note when that differs.

**The same request in both trainers.** se_e2_r with a net per neighbor type
(what DeePMD-kit's PyTorch backend builds), 20,000 steps of one frame, four
seeds (11 to 14) for each trainer; DeePMD-kit 3.1.3 in float64 on the request
files omniMD ran. All models scored on the pipeline's 83-frame sealed test
by `omnimd-native-gpu-test` (`score_groups.py`); smallest and largest of the
four:

| | omniMD float64 | omniMD float32 networks | DeePMD-kit |
|---|---:|---:|---:|
| sealed test, force RMSE (eV/Å) | 0.3040 to 0.3517 | 0.3259 to 0.3445 | 0.3384 to 0.3471 |
| sealed test, energy RMSE (meV/atom) | 9.36 to 22.96 | 9.56 to 19.44 | 10.33 to 19.13 |
| time for the four models | 2.7 min at once | 2.1 min at once | 34.3 min one after the other |

- Same quality: the ranges overlap overall and in each of the eight systems,
  for forces and for energies (per system in
  [`native/GPU_TRAINING.md`](../../native/GPU_TRAINING.md)). 20,000 steps
  leave this model far from converged for both.
- The times are those of these runs: omniMD's two sets of four shared the
  card with test runs, DeePMD-kit's models took 8.0 to 9.6 minutes each (the
  last two alone on the machine, at 41.7 and 42.2 steps/s). The clean rates
  are in the table above.
- The instrument is the same for both: `omnimd-native-gpu-test` gives the
  energy and force RMSE of `dp test` for DeePMD-kit's four models, converted,
  in all eight systems, 64 numbers, to the seven digits `dp test` prints
  (`hap-test-deepmd-se-r-by-omnimd-rtx4090-2026-11-13.json`).
- A model trained by DeePMD-kit continues in omniMD with its nets shared
  (735,455 parameters): after 5,000 more steps at the last learning rate its
  sealed-test force RMSE is 0.3385, from 0.3384.
- The training frames went to DeePMD-kit as npy systems written back from
  omniMD's dataset (`dataset_to_deepmd.py`): they equal the pipeline's
  source arrays number for number.

**What the radial descriptor gives on this data.** The full schedule of the
2026-11-10 comparison (300,000 steps of one frame, learning rate 1e-3 to
3e-8, energy and force terms, float32 networks, seeds 11 to 14 trained at
once) with se_e2_r in place of se_e2_a, scored on the pipeline's 83-frame
sealed test with `omnimd-native-gpu-test`; smallest and largest of the four
models:

| | se_e2_r, a net per pair | se_e2_r, a net per neighbor type | se_e2_a, a net per pair (2026-11-10) |
|---|---:|---:|---:|
| parameters | 864,455 | 735,455 | 2,664,455 |
| sealed test, force RMSE (eV/Å) | 0.1553 to 0.1829 | 0.1527 to 0.1574 | 0.0698 to 0.0723 |
| sealed test, energy RMSE (meV/atom) | 3.13 to 4.51 | 2.72 to 3.75 | 1.64 to 1.78 |
| time for the four models, at once | 14.9 min beside test runs | 11.4 min | 30 min |

- se_e2_r trains 2.3 times faster and is less accurate in the forces of
  every system, 2.1 to 2.6 times overall (per system in
  [`native/GPU_TRAINING.md`](../../native/GPU_TRAINING.md)): without angular
  information it is not a substitute for se_e2_a here.
- Sharing the nets between the central types costs nothing here: the force
  RMSE is as low or lower, and the seeds spread by 3 percent in it where the
  nets of the pairs spread by 18 (se_e2_a: 3.6).
- The se_e2_a models are those of 2026-11-10, scored again: the same numbers.

Raw numbers: `hap-train-speed-descriptors-rtx4090-2026-11-13.json` (rates,
stage times, DeePMD-kit's own timings),
`hap-train-se-r-against-deepmd-rtx4090-2026-11-13.json` (the 20,000-step
models of both trainers),
`hap-test-deepmd-se-r-by-omnimd-rtx4090-2026-11-13.json` (`dp test` against
`omnimd-native-gpu-test`) and
`hap-train-ensemble-se-r-float32-omnimd-rtx4090-2026-11-13.json` (the full
schedule).

# The se_e2_r descriptor, 2026-11-12

A native model can have DeePMD-kit's radial descriptor (`se_e2_r`, also
`se_r`): a fifth of the mean of the embedding rows of an atom's neighbor
slots, without the angular part of se_e2_a. It is evaluated on the CPU and on
the GPU runtime (float64 or float32, exact embedding nets or tables, batches
of frames and committees of models) and converted from DeePMD-kit 3.1.3
`.dp`/YAML by `convert_deepmd.py`. This section is inference; training came
a day later and is the section above. Format and formulas are in
[`native/README.md`](../../native/README.md#model-format-v1).

**Agreement with DeePMD-kit 3.1.3** (PyTorch backend, CPU, float64):

- A fixture of 27 atoms of two types with a normalization of its own for
  each (`native/tools/make_se_r_fixture.py`), periodic and without a cell.
  The CPU evaluation gives DeePMD's energy within 7e-15 eV, its forces within
  1e-17 eV/Å (the largest force is 7e-3 eV/Å) and its virial within 1.2e-16
  eV. The GPU runtime in float64 passes the same comparison, and that with a
  second model whose `sel` of [4, 6] is far below the some 23 neighbors of
  an atom, where the result depends on which neighbors are kept.
- The water cases below at 192 and 1,536 atoms: float64 within 9.5e-15 eV per
  atom and 1.2e-18 eV/Å (largest force 2.7e-4 eV/Å: the model is untrained),
  with tables 2e-16 eV/Å, float32 within 6.7e-9 eV per atom and 5.9e-10 eV/Å.

**Water benchmark with an se_e2_r model** of the sizes of the se_e2_a one
(rcut 6.0 Å, sel [46, 92], embedding [25, 50, 100], fitting [240, 240, 240]
on the 100 embedding outputs; untrained, seeded weights; `make_water_case.py
--descriptor se_e2_r`). ms per energy, force and virial evaluation. DeePMD:
LAMMPS `pair_style deepmd`, NVE loop time per step
(`deepmd-3.1.3-lammps-se-r-2026-11-12.csv`). omniMD: `omnimd-native-gpu-eval`
in process (`omnimd-gpu-se-r-rtx4090-2026-11-12.csv`, one run each; a second
run agreed within 3%):

| atoms | precision | DeePMD | omniMD | speed-up | omniMD, tables |
|---:|---|---:|---:|---:|---:|
| 192 | fp64 | 5.90 | 0.98 | 6.0× | 0.36 |
| 1,536 | fp64 | 26.3 | 6.03 | 4.4× | 2.12 |
| 12,288 | fp64 | 193 | 47.3 | 4.1× | 15.7 |
| 98,304 | fp64 | error | 377 | | 125 |
| 192 | fp32 | 4.96 | 0.26 | 19× | 0.20 |
| 1,536 | fp32 | 7.38 | 1.16 | 6.4× | 0.80 |
| 12,288 | fp32 | 52.9 | 6.93 | 7.6× | 4.24 |
| 98,304 | fp32 | error | 55.1 | | 34.8 |

- As in the se_e2_a comparison, LAMMPS keeps a neighbor list for several
  steps and omniMD searches at every evaluation, and LAMMPS stops at 98,304
  atoms with a TorchScript error. A compressed DeePMD model of this
  descriptor was not timed.
- Against se_e2_a in omniMD, same script, build and day
  (`omnimd-gpu-rtx4090-2026-11-12.csv`): float64 0.98 against 1.46 ms at 192
  atoms and 47.3 against 68.9 at 12,288; float32 with tables 0.20 against
  0.25, 0.80 against 0.93, 4.24 against 5.80 and 34.8 against 45.9 ms.
- Where the time goes at 98,304 atoms in float32 with tables (34.8 ms; stage
  times with a synchronization after each): embedding tables 9.3 ms, neighbor
  search 6.3, forces 5.6, fitting 4.7, descriptor 4.5. The descriptor only
  adds up embedding rows, and the force kernel only contracts their
  derivatives with one vector per atom: both read from memory what the
  embedding stage has just written there. A kernel that summed the rows as
  it made them would not have to store them; that is not built.
- Through the engine, `run` takes such a model on the CPU and on the GPU
  runtime like any native model (tests `engine/tests/se_e2_r.rs`: the GPU
  run follows the CPU trajectory within 1e-10 Å over 60 steps, and the error
  of the total energy falls about fourfold when the time step is halved).

# Float32 models without double precision between the environment and its adjoint, 2026-11-11

A float32 model ran its networks in single precision and everything around
them in double: the environment rows, the sums that make B, the descriptor
and the first part of the force kernel. On this card double precision has a
sixty-fourth of the rate of single, and the descriptor kernel does little
else: four multiply-adds for every neighbor and embedding output.

Now the potential keeps what lies between the environment matrix and its
adjoint in the precision of the networks: the environment rows as they are
stored, B, the descriptor and the adjoint of B. Geometry stays double: the
rows are worked out in double before they are stored, and their Jacobian
with the sums that give forces and virial is double. A float64 model
computes what it did (the sums of B run type by type now, so its last digits
moved); the trainer keeps double precision there (the kernels take the
precision as a parameter). The descriptor kernel also copies an atom's
environment rows and its number of neighbors of each type to shared memory
before it sums them.

**Passes over copies of one HAP frame**, microseconds per pass, float32 with
compressed embedding, the two builds alternated four times and the best run
of each kept (`omnimd-native-gpu-eval --bench 1500 --bench-batches
1,2,4,8,16`):

| frames | 88 atoms, before | now | 169 atoms, before | now | 224 atoms, before | now |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 197 | 178 | 253 | 215 | 272 | 238 |
| 2 | 249 | 215 | 362 | 305 | 459 | 380 |
| 4 | 361 | 307 | 655 | 536 | 824 | 677 |
| 8 | 666 | 554 | 1262 | 1031 | 1545 | 1347 |
| 16 | 1270 | 1043 | 2108 | 1843 | 2498 | 2105 |

**Water**, ms per evaluation (`--bench K`, alternated three times, best):

| atoms | fp32 compressed, before | now | fp32, before | now | fp64 compressed, before | now | fp64, before | now |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 192 | 0.279 | 0.242 | 0.328 | 0.291 | 0.797 | 0.794 | 1.319 | 1.315 |
| 1,536 | 1.144 | 0.936 | 1.531 | 1.326 | 4.874 | 4.866 | 8.804 | 8.807 |
| 12,288 | 7.01 | 5.66 | 9.59 | 8.33 | 37.00 | 37.01 | 68.37 | 68.40 |
| 98,304 | 56.1 | 45.5 | 76.5 | 66.4 | | | | |

- A float32 pass is 10 to 19% faster at every size; float64 is unchanged.
  With compressed embedding the 12,288 atoms take 5.7 ms where LAMMPS
  `pair_style deepmd` with the compressed float32 model took 32.5 (the
  record of 2026-11-10 below).
- **The exploration of the section below** (16 runs of 40,000 steps, four
  models compared every 50 steps): 80.0 s of stepping with the previous
  build run again, 69.6 s now, 9,198 run-steps per second
  (`hap-explore-all-rtx4090-2026-11-11-r2.json`).
- **Agreement with DeePMD-kit** on the 83 HAP test frames (`hap_check.py`,
  largest difference over the four models, before and now):

  | mode | energy per atom (eV) | force (eV/Å) | virial (eV) |
  |---|---:|---:|---:|
  | float64 | 1.8e-13, 1.8e-13 | 5.6e-13, 5.6e-13 | 1.1e-12, 1.1e-12 |
  | float64, compressed | 8.4e-10, 8.4e-10 | 3.9e-6, 3.9e-6 | 2.0e-5, 2.0e-5 |
  | float32 | 2.4e-7, 3.4e-7 | 7.7e-6, 8.9e-6 | 7.9e-5, 1.1e-4 |
  | float32, compressed | 3.7e-7, 4.4e-7 | 7.3e-6, 8.7e-6 | 7.3e-5, 8.1e-5 |

  The float32 modes move by a factor of 1.1 to 1.4, within the order they
  had: a sum of some hundred products in single precision adds about what
  the single-precision networks already did. They remain three to four
  orders of magnitude below the models' own test errors (0.014 to 0.098
  eV/Å).
- Where the time goes at 98,304 atoms now (45.5 ms; stage times with a
  synchronization after each): forces 11.4 ms (15.5 before), embedding tables
  9.4, fitting 8.5, neighbor search 6.1, descriptor 5.6 (11.9 before). The
  descriptor reads 3.5 GB of embedding rows in those 5.6 ms (98,304 atoms
  with 89.5 neighbors each and 100 values a neighbor): it moves at the rate
  of the memory now, as do the embedding stage that writes those rows and
  the force kernel that reads them again. Copying the environment rows to shared
  memory changed nothing there; for small systems, where the time of a
  launch is the latency of its loads, it took another 5% off the pass (88
  atoms: 190 to 180 microseconds, the two variants alternated).
- Tests: an embedding wider than a warp and a type without neighbor slots
  were added to the comparison with the CPU reference (the first because two
  mutants of the new shared-memory layout survived until a kernel had more
  than one warp of threads at work).

# An exploration in one run, and its candidates, 2026-11-11

`collect-candidates` reads the trajectories of runs that carried the members
of their ensemble along and writes the candidate frames of all of them as one
dataset, at most so many of a run and those evenly spread in time, with a
summary of the frames the members agree on
([`engine/MODEL_DEVIATION.md`](../../engine/MODEL_DEVIATION.md#8-the-candidates-of-an-exploration)).
With `run-replicas` that makes an exploration two commands.

**An exploration with the pipeline's protocol** (`hap_explore_all.py`): the
eight systems of the HAP case (54 to 224 atoms) from their first frame at 300
and at 500 K, so 16 runs and 1,912 atoms a step; 40,000 steps of 0.5 fs each;
model 0 driving and all four models compared every 50 steps; window 0.10 to
0.30 eV/Å, at most 30 candidates a run. Compressed float32, CSVR thermostat.
In the second column the six bulk systems run at 300 K at 1.01325 bar with a
fully flexible cell, as the pipeline explores them from its iteration 4 on.
Raw numbers in `hap-explore-all-rtx4090-2026-11-11.json` and
`hap-explore-all-npt-rtx4090-2026-11-11.json`:

| | fixed cells | bulk at 300 K at constant pressure |
|---|---:|---:|
| stepping, 16 runs of 40,000 steps | 79.2 s | 82.7 s |
| one step of all 16 runs | 1.98 ms | 2.07 ms |
| run-steps per second | 8,077 | 7,743 |
| the `run-replicas` process in all | 81.7 s | 84.9 s |
| `collect-candidates` | 1.9 s | 1.9 s |
| sampled frames | 12,816 | 12,816 |
| accurate, candidate, failed | 11,360 / 1,448 / 8 | 11,430 / 1,377 / 9 |
| picked | 144 | 141 |

- For scale, two records of LAMMPS `pair_style deepmd` with the same four
  models and the same sampling (the section of 2026-11-10 below): one run
  alone on this card took 12.8 to 16.5 ms a step, 61 to 78 run-steps per
  second; the pipeline's own logs show 52 ms a step with three runs sharing
  the card, 58 run-steps per second in all. The 640,000 run-steps of this
  exploration are about three hours at those rates and 79 seconds here, a
  factor of 100 to 140. The thermostats differ (Nose-Hoover there), which
  does not affect the cost of a step.
- The pipeline explores 36 runs an iteration since it added further phases;
  the case here holds the eight systems of its sealed test.
- Constant pressure for six of the sixteen runs costs 4%: every ten steps
  their cell moves take one more evaluation, of those six systems together.
- Outside the stepping loop the process spends 2.5 s, mostly on loading four
  95 MB models and building their tables. The sixteen trajectories take 300
  MB; reading them twice for the candidates takes 1.9 s.
- The 500 K runs are the same requests in both columns and count
  differently: reductions on the device are not ordered, so two runs of one
  request agree to rounding at first and part ways like any two trajectories
  of a chaotic system.
- The counts say how far four models of one round agree along these
  particular runs. They are not a statement about the accuracy of the
  models, which the pipeline marks as not production-qualified.

# Fitting nets: a weight read serves two rows, 2026-11-11

The batch timings below end in a plateau: between some 300 and 1,400 atoms a
pass, the fused fitting kernels were the largest stage and cost the same per
row whatever the rows. Taken apart by leaving out one launch at a time, the
stage of 2,816 rows was 0.07 microseconds a row in the forward tiles of the
first layer, 0.20 in the layers after it and 0.19 in the backward tiles.

Two changes, both in `mlmd/gpu/src/fused.rs`: the layers after the first take
two rows a block, so that a weight read from global memory serves both; and
the tile of the first layer's transpose does two rows a warp, as the forward
tile already did. Why two and not more is in
[`gpu/README.md`](../../gpu/README.md).

**The fitting stage alone**, microseconds per call for 1600 -> 240 -> 240 ->
240 -> 1 nets in float32, rows in the proportions of the HAP bulk frame (best
of four, the variants alternated in one process; the probe `fitting_costs`
of `gpu/tests/costs.rs` prints the column "now" as "tiles"):

| rows | before | now |
|---:|---:|---:|
| 88 | 75 | 67 |
| 176 | 108 | 86 |
| 352 | 166 | 148 |
| 704 | 341 | 255 |
| 1,408 | 655 | 496 |
| 2,816 | 1331 | 1052 |

**Whole passes**, microseconds per pass over copies of one frame, float32
with compressed embedding, the two builds alternated three times and the
best run of each kept (`omnimd-native-gpu-eval --bench 1500 --bench-batches
1,2,4,8,16`):

| frames | 88 atoms, before | now | 169 atoms, before | now | 224 atoms, before | now |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 208 | 201 | 272 | 254 | 307 | 275 |
| 2 | 272 | 249 | 391 | 363 | 512 | 461 |
| 4 | 390 | 362 | 755 | 664 | 925 | 822 |
| 8 | 781 | 677 | 1501 | 1276 | 1568 | 1578 |
| 16 | 1387 | 1286 | 2154 | 2153 | 2515 | 2522 |

- A single frame is 3 to 10% faster, a pass of two to eight frames 7 to 15%
  as long as it stays on the fused kernels.
- With the fused kernels faster, they now meet the layer-by-layer cuBLAS path
  near 340 atoms a type and model instead of 256 (measured with five types
  at 1,800 to 2,000 atoms a pass and with two types at 680), and the switch
  moved there. That is the gain at 8 frames of 169 atoms and at 16 of 88;
  beyond the switch a pass is cuBLAS as before (8 and 16 frames of 224 atoms,
  16 of 169: equal within the noise of the measurement).
- What is left of the fitting stage with many rows: 0.07 microseconds a row
  in the forward tiles, 0.14 in the layers after the first, 0.15 in the
  backward tiles.
- The tables below were measured before this change. Their entries for
  passes of up to some 1,700 atoms in float32 are that much lower now; the
  float64 ones are as they were (the tiles are a float32 path).

# Model deviation along a run, 2026-11-11

A `run` or `run-replicas` request can name the other members of its model's
ensemble (`deviation`). The model of the run drives the dynamics; at every
sampled frame all members are evaluated, as one committee on the GPU runtime,
and the frame is written with their deviation and whether that makes it a
candidate. `import-trajectory` can then keep the candidates only. Exploration
and the comparison of the members were two passes over every frame before
(run, import, `model-deviation`); they are one now.

**Microseconds per step and replica** (`hap_replicas.py --deviation`: NVT at
300 K, 0.5 fs, sampled every 50 steps; the four HAP models, model 0 driving;
least of two runs; raw numbers in `hap-run-deviation-rtx4090-2026-11-11.csv`):

| system (atoms) | mode | run | with the members | 16 replicas | with the members |
|---|---|---:|---:|---:|---:|
| HAP bulk (88) | float32, compressed | 212 | 225 | 88 | 95 |
| | float64 | 738 | 786 | 525 | 563 |
| HAP(001) + water + CO2 (169) | float32, compressed | 285 | 302 | 143 | 152 |
| | float64 | 1271 | 1349 | 984 | 1062 |
| monetite (224) | float32, compressed | 317 | 339 | 169 | 181 |
| | float64 | 1539 | 1654 | 1365 | 1475 |

- The members cost 6 to 8% of a run when one frame in fifty is sampled: three
  more model evaluations per fifty steps, all in the pass that the sampled
  frame costs anyway.
- For scale: LAMMPS `pair_style deepmd` with the same four models and the
  same sampling (model 0 drives, all four are evaluated every 50 steps) took
  12.8, 16.5 and 15.5 ms per step for these systems on this card (the table
  of 2026-11-10 below; Nose-Hoover there, CSVR here). That is 9 to 16 times
  the float64 column with the members and 46 to 57 times the compressed
  float32 one.
- On the CPU the deviation of every sampled frame equals, to the last digit,
  what `model-deviation` computes from the imported trajectory, and the run
  itself is the run without the members (tests `run_deviation.rs`). On the
  GPU runtime the frames' deviations agree with the CPU's within 1e-9 eV/Å in
  float64 (`gpu_runtime.rs`).

# Several runs advanced together, and a lighter step, 2026-11-11

Two changes to molecular dynamics through `omnimd-mlmd`, both on the host.

**Replicas.** `run-replicas` advances several independent systems of one
model in step: one model evaluation per step for all of them, which the GPU
runtime answers in one pass over the device (the batches of the section
below), and one more for the systems whose cell moves at that step. Each
replica has its own ensemble and writes the trajectory and checkpoints it
writes alone; on the CPU they are identical to those of the single runs.

**The step itself.** A step used to copy the whole system, names and
molecules included, and to build the frame handed to the model five times
over; it now works on the system in place and takes the step back if any
part of it fails. The host's share of a step, measured with a model that
costs nothing (`tests/step_cost.rs`):

| atoms | NVE step, before | now | NVT step, before | now |
|---:|---:|---:|---:|---:|
| 88 | 13.4 µs | 1.0 µs | 20.7 µs | 1.75 µs |
| 224 | 35.7 | 2.5 | 50.7 | 3.9 |
| 1,024 | 165 | 11.6 | 222 | 16.3 |

Trajectories and checkpoints of the CPU path are the same bytes as before
(NVE, NVT and NPT runs of 400 steps compared between the two builds).

**Microseconds per step and replica** (`hap_replicas.py`: NVT at 300 K, CSVR
thermostat, 0.5 fs, sampled every 50 steps, model 0 of the HAP ensemble;
replicas of one system with different seeds; the engine's own count of its
stepping time, least of two runs; raw numbers in
`hap-replicas-rtx4090-2026-11-11.csv`). Float32 networks with compressed
embedding:

| system (atoms) | plain run, before | plain run | 2 replicas | 4 | 8 | 16 | 32 |
|---|---:|---:|---:|---:|---:|---:|---:|
| HAP bulk (88) | 235 | 215 | 144 | 102 | 104 | 90 | 71 |
| HAP(001) + water + CO2 (169) | 320 | 285 | 208 | 197 | 200 | 146 | 121 |
| monetite (224) | 361 | 320 | 271 | 242 | 208 | 171 | 138 |

Float64 networks:

| system (atoms) | plain run, before | plain run | 2 replicas | 4 | 8 | 16 | 32 |
|---|---:|---:|---:|---:|---:|---:|---:|
| HAP bulk (88) | 764 | 744 | 653 | 551 | 534 | 525 | 522 |
| HAP(001) + water + CO2 (169) | 1310 | 1272 | 1063 | 1039 | 1014 | 988 | 973 |
| monetite (224) | 1587 | 1544 | 1578 | 1447 | 1392 | 1372 | 1355 |

- A plain run is 8 to 11% faster in compressed float32 (20 to 41 µs less a
  step) and about 3% faster in float64, from the lighter step alone. ("Before"
  is the previous build timed by the difference of two runs of different
  length; that build did not report its stepping time.)
- Replicas in compressed float32: sixteen 88-atom systems advance at 90 µs
  per step each and thirty-two at 71 µs, against 215 µs alone, that is 2.4
  and 3.0 times the simulated time per day from one card (607 ns per day in
  all for thirty-two replicas at 0.5 fs, 19 for each, against 200 for one
  run). For
  169 and 224 atoms the gain is 2.0 and 1.9 times at sixteen replicas and 2.4
  and 2.3 times at thirty-two.
- The engine adds some 5 to 15 µs per replica and step to the evaluation of
  the batch (integrator, building frames, sampled output), so the table follows
  the batch timings below; the plateau between 300 and 1,400 atoms per pass
  is the fused fitting kernel, as there.
- Float64 gains 1.1 to 1.4 times, as in the batch timings.
- *Corrected on 2026-12-26:* this section said 19,400 ns per day in all. The
  script took the rate of the whole batch for that of one replica and multiplied
  it by their number once more. The script is right now, and the two ns-per-day
  columns of this table's file and of `hap-run-deviation-rtx4090-2026-11-11.csv`
  were put right from the recorded times; no time was measured again and none
  has changed.
- GPU replicas against CPU replicas of the same request (three systems, NVE,
  NPT with cell moves, NVT without a cell; test `gpu_runtime.rs`): sampled
  frames within 1e-9 over 40 steps in float64.

# Batches of frames and committees of models, 2026-11-11

A system of a hundred atoms leaves most of the card idle: its evaluation is a
dozen launches of a few microseconds that wait for each other. The GPU
se_e2_a path now takes more work per launch in two ways (layout in
[`gpu/README.md`](../../gpu/README.md)). A batch of frames is one list of
atoms on the device, with a neighbor search that keeps the frames apart; and
models of one architecture, such as an ensemble kept for model deviation, are
a second dimension of every launch, with one neighbor search for all of them.

**Microseconds per frame and model** in process (`hap_batch.py`, which runs
`omnimd-native-gpu-eval --bench-batches` over copies of one frame; least of
three runs; raw numbers in `hap-batch-rtx4090-2026-11-11.csv`). HAP models,
float32 networks with compressed embedding:

| system (atoms) | models | 1 frame | 2 | 4 | 8 | 16 | 32 | 64 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| HAP bulk (88) | 1 | 206 | 134 | 96 | 98 | 85 | 65 | 56 |
| | 4 | 125 | 97 | 87 | 84 | 76 | 60 | 49 |
| HAP(001) + water + CO2 (169) | 1 | 272 | 196 | 190 | 183 | 134 | 110 | 99 |
| | 4 | 199 | 174 | 161 | 164 | 122 | 98 | 88 |
| monetite (224) | 1 | 306 | 259 | 231 | 193 | 158 | 130 | 130 |
| | 4 | 233 | 221 | 208 | 176 | 139 | 123 | 119 |

Float64 networks:

| system (atoms) | models | 1 frame | 2 | 4 | 8 | 16 | 32 | 64 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| HAP bulk (88) | 1 | 733 | 643 | 542 | 521 | 521 | 515 | 504 |
| | 4 | 539 | 522 | 517 | 511 | 499 | 498 | 496 |
| HAP(001) + water + CO2 (169) | 1 | 1249 | 1045 | 1023 | 986 | 958 | 948 | 941 |
| | 4 | 1006 | 970 | 952 | 939 | 931 | 927 | 926 |
| monetite (224) | 1 | 1522 | 1563 | 1428 | 1372 | 1351 | 1337 | 1329 |
| | 4 | 1409 | 1356 | 1347 | 1325 | 1315 | 1314 | 1313 |

- **Batches** (one model, float32 compressed): a frame in a batch of 16
  costs 0.41 of a frame alone for 88 atoms, 0.49 for 169 and 0.52 for 224;
  in a batch of 64, 0.27, 0.36 and 0.42. Sixteen copies of the 88-atom
  system are evaluated in 1.36 ms, against 3.3 ms one after the other.
- **Committees**: the four models on one frame, which is what model deviation
  along a trajectory asks for, cost 0.50 ms for 88 atoms against 0.82 ms one
  by one (1.65 times faster), 0.80 against 1.09 ms for 169 atoms and 0.93
  against 1.22 ms for 224.
- **Float64** gains 1.15 to 1.45 times: its arithmetic already keeps the
  double precision units of the card busy for a single frame, so only the
  launches and the shared neighbor search are saved.
- Where the gain ends. With more atoms in a pass the launches no longer
  count and the stages are bound by what they compute: for 8 frames of 88
  atoms the fused fitting kernel is 44% of the pass (its layers after the
  first read their weights a row at a time), the force kernel 20%, the
  descriptor 14%. Above 256 atoms per type and model the fitting nets go
  layer by layer through cuBLAS, which costs 0.68 ms in launches for five
  types whatever the rows and little more for more rows; the two paths
  cross near 1,400 atoms as before, and between some 300 and 1,400 atoms a
  pass gains little per frame (the plateau at 2 to 8 frames of 169 atoms).
  That range is the next thing to work on.
- **Agreement.** The four models as one committee over the 83 HAP test
  frames in batches of 16 (`hap_batch.py --check`), each member against
  DeePMD's own evaluation with that model: float64 within 1.8e-13 eV per
  atom and 5.6e-13 eV/Å, float64 compressed 8.4e-10 and 3.9e-6, float32
  3.1e-7 and 8.5e-6, float32 compressed 4.5e-7 and 1.0e-5. The float64
  numbers are those of the single model; the float32 ones differ in the
  last digits because batches of that size take the cuBLAS fitting path. A
  batch gives each frame the neighbors it gets alone, bit for bit (tested
  against each system searched alone).

**Model deviation through the engine** (`hap_deviation.py`:
`omnimd-mlmd model-deviation`, the four models on `cuda:0`, the 83 frames of
54 to 224 atoms; time per frame from two runs over the frames once and twelve
times, which takes out loading; this build against the one before, which
evaluated member by member and frame by frame):

| mode | before, ms per frame | now | frames per second |
|---|---:|---:|---:|
| float64 | 3.79 | 2.42 | 1.57 times |
| float32, compressed | 1.17 | 0.47 | 2.48 times |

The deviations of the two builds agree to 3e-15 eV/Å in float64 (1e-6 in
compressed float32) and with those computed from DeePMD's reference forces to
1e-14 eV/Å (4e-6). A whole run over the 83 frames took 1.7 s in float64 and
4.9 s compressed: loading four models, and for the compressed mode building
their embedding tables, about 0.8 s per model on one thread. The tables are
now built on all cores: a process that loads one model, builds its tables and
evaluates a frame takes 0.68 s instead of 1.40 s (0.48 s without tables), and
with the four models as a committee 1.69 s instead of 4.98 s (0.94 s without).

`batch-eval` reads a dataset the same way, a batch of frames per pass.

# Fitting nets with the first layer in tiles, 2026-11-11

After the rework below the fitting nets were 40 to 60% of a small system's
evaluation, bound by reading their weights from global memory a row at a
time. For rows grouped by network (`GradientNetwork::forward_gradient_grouped`)
the first layer, 1600 to 240 here and three quarters of the arithmetic, now
goes through shared memory in tiles that serve all rows of a chunk; the other
layers stay row by row. Layout and measurements are in
[`gpu/README.md`](../../gpu/README.md).

**Microseconds per evaluation** in process (`omnimd-native-gpu-eval --bench
2500`), same HAP model and frames, the previous build and this one alternated
four times and the best run of each kept:

| system (atoms) | fp32 | fp32, tiles | fp32 compressed | fp32 compressed, tiles |
|---|---:|---:|---:|---:|
| HAP bulk (88) | 269 | 230 | 244 | 205 |
| HAP(001) + water + CO2 (169) | 473 | 368 | 402 | 301 |
| monetite (224) | 552 | 421 | 477 | 356 |

- Float32 evaluations are 1.17 to 1.34 times faster. Float64 is unchanged:
  there the arithmetic is the bound and the tiles measured slower (88 atoms,
  compressed: 457 to 503), so they stay off.
- The fitting kernels alone, 1600 -> 240 -> 240 -> 240 -> 1 nets, per call
  (`fitting_costs` probe): 88 rows in four type runs 125 to 81 µs, 224 rows
  270 to 149, 1024 rows of one type 757 to 498.
- Agreement with DeePMD on the 83 HAP test frames (`hap_check.py`): float32
  within 2.4e-7 eV per atom and 7.5e-6 eV/Å as before; float64 unchanged.
- Why best runs: the card is shared with the desktop (an animated wallpaper
  takes up to a fifth of it), single runs of one build differ by 10 to 25%
  and the best of four by about 2% (the float64 modes, whose code did not
  change, came out within 2% of their previous value). Whole-process
  timings of molecular dynamics through the engine scatter too much under
  that load to resolve this gain, so the table of steps below stands as the
  last clean record of those.
- The trainer, measured again on the idle card for the rework below (it
  shares those kernels; it does not use the tiled ones): float32 597 to 622,
  626 to 649 and 688 to 700 steps/s for 1, 2 and 4 requests at once; float64
  unchanged within the scatter (best of two alternated rounds 240 and 282,
  304 and 308, 333 and 336).

# Evaluation after the call and double-precision rework, 2026-11-10 (r3)

The GPU se_e2_a path was measured piece by piece (`mlmd/gpu/tests/costs.rs`,
results and consequences in [`gpu/README.md`](../../gpu/README.md)) and
rebuilt around what that showed: a host call costs 5 to 10 microseconds, a
division in double precision as much as sixty multiplications, and most
neighbor slots are empty. Same models, frames and protocols as the tables
further down; the previous build was run again in the same session.

**ms per MD step**, NVT at 300 K through `omnimd-mlmd`
(`hap-omnimd-rtx4090-2026-11-10-r2.csv`), LAMMPS from the record below:

| system (atoms) | LAMMPS `pair_style deepmd` | fp64 | fp64 compressed | fp32 | fp32 compressed |
|---|---:|---:|---:|---:|---:|
| HAP bulk (88), previous build | | 1.60 | 0.84 | 0.58 | 0.47 |
| HAP bulk (88) | 13.6 | 0.80 | 0.49 | 0.31 | 0.29 |
| HAP(001) + water + CO2 (169), previous build | | 2.70 | 1.35 | 0.83 | 0.77 |
| HAP(001) + water + CO2 (169) | 15.7 | 1.38 | 0.84 | 0.45 | 0.42 |
| monetite (224), previous build | | 3.10 | 1.26 | 0.86 | 0.75 |
| monetite (224) | 14.6 | 1.64 | 0.88 | 0.53 | 0.48 |

(The previous build's monetite row is the morning's record: its rerun
overlapped another load on the card.)

**ms per evaluation**, water (`omnimd-gpu-rtx4090-2026-11-10-r3.csv`):

| atoms | fp64 | fp64 compressed | fp32 | fp32 compressed |
|---:|---:|---:|---:|---:|
| 192, previous build | 1.97 | 1.04 | 0.69 | 0.65 |
| 192 | 1.47 | 0.83 | 0.47 | 0.39 |
| 1,536, previous build | 13.1 | 6.28 | 2.43 | 1.92 |
| 1,536 | 9.21 | 5.10 | 1.53 | 1.22 |
| 12,288, previous build | 99.6 | 46.1 | 16.7 | 12.4 |
| 12,288 | 70.1 | 38.7 | 9.59 | 7.24 |
| 98,304, previous build | 798 | 367 | 132 | 100 |
| 98,304 | 564 | 304 | 76.6 | 57.4 |

- Molecular dynamics of the HAP systems is 1.4 to 2.1 times faster per step
  than a day earlier, and 9 to 17 times (float64) or 30 to 47 times
  (compressed float32) faster than the LAMMPS record. Large systems gain 1.2
  to 1.7 times.
- Agreement is unchanged. All 83 HAP test frames, four models, four modes
  against DeePMD (`hap_check.py`): float64 within 1.8e-13 eV per atom and
  5.6e-13 eV/Å, float32 within 2.4e-7 and 7.5e-6, compressed float64 within
  8.4e-10 and 3.9e-6. Water against DeePMD float64: energy identical, forces
  within 1.8e-17 eV/Å (8.5e-16 compressed). The four-model deviation matches
  the one from DeePMD's forces as before.
- What changed, in the order of what it gave for 88 atoms (compressed
  float32, 0.53 ms per evaluation before):
  - One upload, one download and kept buffers per evaluation instead of
    about thirty device calls: 0.38 ms. The neighbor search alone had made
    fifteen.
  - The neighbor search ranks candidates without running its tie-breaking
    arithmetic for every pair (the compiler had made the branch
    unconditional), scans in single precision before measuring candidates in
    double, and reads positions in cell order: 0.33 ms.
  - No divisions or square roots in double precision per neighbor slot, and
    no work for empty slots (65% of the slots in these systems): 0.265 ms.
- Where the time goes now, 88 atoms, compressed float32 (extra time of
  running one stage twice): fitting nets 0.11 ms, forces 0.03, neighbor
  search 0.03, descriptor 0.025, embedding tables 0.015, environment 0.01.
  The fitting kernel is bound by loading its weights from global memory
  (about 20 ns per weight line and warp); see the section above for what
  was done about it.
  At 98,304 atoms (57 ms): forces 16.3 ms, descriptor 12.6, embedding tables
  10.0, fitting 8.6, neighbor search 5.6.
- The trainer shares the reworked environment, descriptor and force kernels:
  2 to 4% faster in float32, unchanged in float64 (numbers in the section
  above). Its time is in the fitting passes.

# Training on the HAP iteration-0 data, 2026-11-10

`omnimd-native-gpu-train` against the HAP pipeline's four iteration-0 DeePMD
models, on the frames those were trained on (171 frames in 8 systems: the
pipeline's iteration-0 training directory without the 25 lime frames that
were labelled after that training had started), with the same settings
(se_e2_a, `sel` [44, 16, 60, 72, 20], embedding [25, 50, 100], fitting
[240, 240, 240], 2,664,455 parameters, learning rate 1e-3 to 3e-8, 300,000
steps of one frame) and the same loss (energy and force terms; the virial
prefactors 0 to 0.02 leave that term off in DeePMD-kit's PyTorch backend and
in omniMD). Four omniMD models with seeds 11 to 14, trained at once with
float32 networks over float64 parameters; DeePMD trained in float64. Scored
on the pipeline's 83-frame sealed test with `omnimd-native-gpu-test`.

| | omniMD, four models | DeePMD-kit 3.1.3, four models |
|---|---:|---:|
| time for the four | 30 min at once | 30.8 h one after the other |
| sealed test, force RMSE (eV/Å) | 0.0698 to 0.0723 | 0.0699 to 0.0711 |
| sealed test, energy RMSE (meV/atom) | 1.64 to 1.78 | 1.64 to 1.74 |

- Same quality: the ranges of the two sets of four seeds overlap in every
  system, lime included (per-system table in
  [`native/GPU_TRAINING.md`](../../native/GPU_TRAINING.md)). omniMD's seeds
  spread a little wider in the overall force RMSE (3.6 against 1.8 percent).
- About sixty times less time for the ensemble. DeePMD's is the pipeline's
  record on this machine (file times of the four runs; 12.3 steps/s for one
  model alone, 6.5 each for two at once), not re-run here.
- Same exploration. The pipeline's sixteen iteration-0 exploration runs
  (20,000 steps each, a frame every 50) were repeated with omniMD's models
  and, as a control, with DeePMD's own models converted, both through
  `omnimd-mlmd` (`hap_explore.py`). In the eleven runs where the pipeline's
  LAMMPS record has most frames below the 0.1 eV/Å edge of the window, the
  fraction below it differs from the record by at most 0.09 with omniMD's
  models (0.03 without monetite at 300 K, where the edge lies in the middle
  of the distribution) and by at most 0.01 with DeePMD's models; the mean
  deviation differs by -6 to +25 percent and by -14 to +9 percent. In the
  other five runs (the HAP(001) interfaces, monetite at 500 K) the models
  fail in all three. The sixteen runs with their four-model deviations took
  5.1 minutes, 0.58 to 1.21 ms per MD step.
- The same instrument: `omnimd-native-gpu-test` gives the pipeline's recorded
  sealed-test errors of the converted DeePMD models to every printed digit
  (`hap-test-deepmd-iter0-by-omnimd-rtx4090-2026-11-10.json`).
- Which frames DeePMD saw is reconstructed from the pipeline's notes, the
  times of the label files (five lime frames predate the training) and the
  missing lime validation system; that the other systems' frames are
  unchanged since then is an assumption.

Raw numbers: `hap-train-ensemble-float32-omnimd-rtx4090-2026-11-10.json`
(sealed test), `hap-explore-iter0-omnimd-float32-rtx4090-2026-11-10.json` and
`hap-explore-iter0-deepmd-models-by-omnimd-rtx4090-2026-11-10.json`
(exploration).

**Runs on other frames or with another loss, kept as records.** They are
not comparisons with the pipeline's models:

| files (`hap-train-ensemble-float32-…`, `hap-explore-iter0-omnimd-float32-…`) | frames | loss | parameters | force RMSE | energy RMSE | lime force RMSE |
|---|---|---|---|---:|---:|---:|
| `with-lime-virial` | 196, all 30 lime | virial ramped in | float32 | 0.0711 to 0.0742 | 1.47 to 1.58 | 0.0125 to 0.0140 |
| `with-lime` | 196, all 30 lime | energy, force | float32 | 0.0712 to 0.0735 | 1.76 to 1.84 | 0.0129 to 0.0144 |
| `without-lime` | 166, no lime | energy, force | float64 | 0.0771 to 0.0938 | 242 to 763 | 0.1256 to 0.2307 |
| (the comparison above) | 171, 5 lime | energy, force | float64 | 0.0698 to 0.0723 | 1.64 to 1.78 | 0.0183 to 0.0252 |

- The pipeline's models score 0.020 to 0.021 on lime: between the runs with
  thirty lime frames and with none, which is how the difference in the
  training sets was found. Without lime frames the other systems are scored
  like the pipeline's; only lime fails, and with it the overall numbers.
- With float32 parameters the energy error is higher than with float64
  parameters under the same float32 networks: steps at the end of the
  schedule are below the spacing of float32 numbers. One member, last third
  repeated: 1.84 meV/atom with float32 parameters, 1.61 with float64
  networks, 1.61 with float32 networks over float64 parameters.
- `hap-train-omnimd-rtx4090-2026-11-10.json` is one float64 model of the
  first version of the trainer on the 196 frames with the virial ramped in,
  in 88 minutes (force RMSE 0.0719, energy 1.27 meV/atom).

**Trainer speed** on this model and the 196 frames (steps per second; 20,000
steps in float32, 6,000 in float64, nothing else on the card):

| requests at once | float32, each | float32, total | float64, each | float64, total |
|---:|---:|---:|---:|---:|
| 1, first version | 118 | 118 | 58 | 58 |
| 1 | 604 | 604 | 289 | 289 |
| 2 | 324 | 648 | 160 | 321 |
| 4 | 179 | 715 | 88 | 352 |

- From the first version to this one: networks evaluated as sets (284 and 92
  for one request), parameter gradients in one kernel (402 and 191), no
  embedding rows for empty neighbor slots, of which these frames have about
  two thirds (567 and 297), neighbor lists kept per frame (661 and 294),
  float64 parameters under float32 networks and float32 dot products in
  partial sums (604 and 289).
- A float32 step takes 1.87 ms with every stage timed, of which the two
  fitting passes take 0.85; requests trained at once gain 7 to 22 percent in
  total. Separate trainer processes did not add up with the first version
  (two at once 24.8 steps/s each, four 12.3 each, against 57.9 for one).
- The training set can be produced by omniMD alone: `import-deepmd` for each
  system with `id_prefix` and the common `type_map`, then `merge-datasets`,
  give the 196 frames of the directory in the order of the preparation
  script, with no numeric difference.

# Constant pressure against the pipeline's LAMMPS run, 2026-11-10

HAP bulk (88 atoms), 300 K, 1.01325 bar, fully flexible cell, 0.5 fs, 100,000
steps, sampled every 50 steps, driven by the iteration-4 model 0. LAMMPS: the
pipeline's own exploration run (`fix npt temp 300 300 0.05 tri 1.01325 1.01325
0.5`, Nose-Hoover chains; model 0 drives and all four TensorFlow models are
evaluated every 50 steps), read from its `log.lammps` and `traj.dump`.
omniMD: `npt_csvr_crescale` with the same temperature, pressure and time
constants (CSVR thermostat 50 fs,
stochastic cell rescaling 500 fs, assumed compressibility 1e-6 per bar,
`triclinic` coupling, a cell move every 10 steps), started from the same
`conf.lmp` (`hap_npt.py`, `hap-npt-omnimd-rtx4090-2026-11-10-*.json`). The
algorithms differ, so the trajectories do; means over the last 40 ps with
standard errors from eight block averages:

| quantity | LAMMPS (recorded) | omniMD float64 | omniMD float64-compressed | omniMD float32 | omniMD float32-compressed |
|---|---:|---:|---:|---:|---:|
| volume (Å³) | 1080.18 ± 0.13 | 1080.82 ± 1.07 | 1080.57 ± 1.11 | 1080.66 ± 1.11 | 1080.70 ± 1.00 |
| potential energy (eV) | -45045.160 ± 0.007 | -45045.174 ± 0.028 | -45045.167 ± 0.025 | -45045.172 ± 0.023 | -45045.171 ± 0.026 |
| temperature (K) | 302.0 ± 0.9 | 300.1 ± 1.5 | 300.0 ± 1.7 | 300.2 ± 1.8 | 300.4 ± 1.5 |
| a (Å) | 9.469 ± 0.000 | 9.485 ± 0.012 | 9.484 ± 0.012 | 9.484 ± 0.012 | 9.485 ± 0.012 |
| b (Å) | 9.471 ± 0.001 | 9.467 ± 0.009 | 9.466 ± 0.009 | 9.467 ± 0.009 | 9.467 ± 0.009 |
| c (Å) | 13.909 ± 0.001 | 13.922 ± 0.019 | 13.921 ± 0.019 | 13.922 ± 0.019 | 13.922 ± 0.019 |
| alpha (°) | 89.97 ± 0.02 | 90.02 ± 0.16 | 90.04 ± 0.15 | 90.05 ± 0.15 | 90.03 ± 0.15 |
| beta (°) | 90.00 ± 0.02 | 89.87 ± 0.11 | 89.86 ± 0.11 | 89.83 ± 0.12 | 89.85 ± 0.11 |
| gamma (°) | 119.99 ± 0.00 | 120.14 ± 0.12 | 120.15 ± 0.11 | 120.15 ± 0.12 | 120.16 ± 0.12 |
| volume std (Å³) | 7.00 | 7.10 | 7.16 | 7.17 | 7.09 |
| pressure (bar) | -1 ± 12 | -607 ± 753 | -585 ± 753 | -612 ± 772 | -591 ± 762 |
| refused cell moves | | 10 of 10000 | 9 of 10000 | 8 of 10000 | 8 of 10000 |
| ms per step | 45.9 | 1.68 | 0.90 | 0.60 | 0.56 |

- Every mean of every mode agrees with the LAMMPS run within 1.4 combined
  standard errors, and the volume fluctuation is the same (7.0 to 7.2 against
  7.0 Å³). The omniMD errors are larger because a first-order barostat lets
  the volume diffuse where Nose-Hoover makes it oscillate: over a time t the
  mean pressure of such a barostat is uncertain by about
  sqrt(2 kT tau / (compressibility V t)), here 1000 bar for 40 ps. The mean
  pressure is therefore a weak check on this time scale and the volume the
  meaningful one.
- About one cell move in a thousand is refused by the acceptance test.
- Each cell move costs one extra evaluation, so NPT with a move every 10
  steps costs 10 to 15 percent more per step than NVT (float64 1.68 against
  1.50 ms; float32 compressed 0.56 against 0.49 ms).
- The recorded LAMMPS time, 45.9 ms per step, comes from the pipeline's
  exploration batch, in which several runs shared the card, so it is not a
  like-for-like speed comparison; alone, LAMMPS takes 13.6 ms per NVT step for
  this system (table below).
- Two runs of the same request do not repeat bit for bit on the GPU runtime
  (the order of atomic force additions varies): a second float64 run gave
  1080.76 ± 1.02 Å³. The four modes above share the seed of thermostat and
  barostat, so their volumes move together; three further seeds of 50 ps
  (float32 compressed) gave 1081.65 ± 0.82, 1080.79 ± 1.43 and 1080.85 ±
  0.87 Å³, and a 400 ps run with a fifth seed 1080.08 ± 0.28 Å³ (LAMMPS:
  1080.18 ± 0.13) with a mean pressure of -17 ± 197 bar, potential energy
  -45045.167 ± 0.004 eV, a = 9.462 ± 0.006, b = 9.474 ± 0.007, c = 13.919 ±
  0.008 Å and gamma = 120.02 ± 0.04 degrees
  (`hap-npt-omnimd-rtx4090-2026-11-10-float32-compressed-400ps.json`).
- The effective energy (total minus thermostat heat minus barostat work)
  drifts by at most 0.009 eV over the 50 ps in every mode.
- The exploration chain on the same system (`hap_npt.py --deviation`,
  `hap-explore-omnimd-rtx4090-2026-11-10.json`): the 2,001 sampled frames of
  a float64 run went through `import-trajectory` and `model-deviation` with
  the four models on the GPU runtime. The mean over frames of the largest
  force deviation is 0.0338 ± 0.0002 eV/Å (the LAMMPS run's `model_devi.out`:
  0.0333 ± 0.0002) and of the mean force deviation 0.01603 ± 0.00004
  (0.01595 ± 0.00005). With the pipeline's window of 0.1 to 0.3 eV/Å both
  count all 2,001 frames as accurate (largest value 0.078 against 0.066).
  Import and deviation of the 2,001 frames took 14.5 s.

# HAP pipeline ensemble: agreement and exploration-style speed, 2026-11-10

Models and frames from the HAP CO2-mineralization pipeline v2 on this machine
(iteration 4: four se_e2_a models, type map Ca P O H C, sel [44, 16, 60, 72, 20],
embedding [25, 50, 100], fitting [240, 240, 240], float64; sealed test of 83
DFT-labelled frames in 8 systems, 54 to 224 atoms). The pipeline marks these
models as not production-qualified; the numbers below are agreement and speed
only. Prepared with `hap_prepare.py`, which reads the pipeline tree and writes
only to `cases/hap/`.

**Agreement with DeePMD-kit 3.1.3** (`hap_check.py`; DeepPot on CPU, all 83
frames, largest difference over the four models):

| omniMD mode | energy per atom (eV) | force (eV/Å) | virial (eV) |
|---|---:|---:|---:|
| float64 | 1.8e-13 | 5.6e-13 | 1.1e-12 |
| float64, compressed | 8.4e-10 | 3.9e-6 | 2.0e-5 |
| float32 | 2.4e-7 | 7.5e-6 | 7.9e-5 |
| float32, compressed | 2.8e-7 | 8.7e-6 | 7.2e-5 |

- The sealed-test errors against the DFT labels come out the same from omniMD
  as from DeePMD (largest shift 6e-14 in float64, 2.4e-7 in float32
  compressed, in eV/atom or eV/Å), and both reproduce the pipeline's recorded
  `sealed_test.json` to its printed precision (3.6e-7 relative).
- No frame exceeds `sel`, and no frame leaves the table range at
  `--compress 0.5`.
- Compression costs more accuracy here than on the untrained water model
  (4e-6 against 9e-16 eV/Å) because trained embedding nets vary faster. It
  remains four orders of magnitude below the models' own test error
  (0.014 to 0.098 eV/Å per system and model).
- Model deviation (`hap_md.py`): `omnimd-mlmd model-deviation` with the four
  models on the GPU runtime gives max/min/mean force deviations within 1e-14
  eV/Å of those computed from DeePMD's reference forces. The whole run over
  83 frames takes about 2 s, including loading four models.

**Speed, ms per MD step** (NVT at 300 K, 0.5 fs). DeePMD: LAMMPS
`pair_style deepmd` with the pipeline's protocol and models (TensorFlow
graphs, skin 0 with a rebuild every step, 2 OpenMP threads;
`hap-lammps-rtx4090-2026-11-10.csv`). omniMD: `omnimd-mlmd run` on the GPU
runtime with the CSVR thermostat, sampled every 50 steps
(`hap-omnimd-rtx4090-2026-11-10.csv`):

| system (atoms) | DeePMD 1 model | DeePMD 4 models | omniMD fp64 | fp64 compressed | fp32 | fp32 compressed |
|---|---:|---:|---:|---:|---:|---:|
| HAP bulk (88) | 13.6 | 12.8 | 1.50 | 0.78 | 0.52 | 0.49 |
| HAP(001) + water + CO2 (169) | 15.7 | 16.5 | 2.57 | 1.19 | 0.80 | 0.69 |
| monetite (224) | 14.6 | 15.5 | 3.10 | 1.26 | 0.86 | 0.75 |

- omniMD float64 gives DeePMD's forces to rounding and is 4.7 to 9 times
  faster per step; compressed float64 is 11 to 17 times faster and compressed
  float32 19 to 28 times.
- "4 models" is the pipeline's exploration setting: model 0 drives the
  dynamics and all four are evaluated every 50 steps. omniMD runs the
  deviation as a separate command over the sampled frames (about 25 ms per
  frame including model loading, so under 1 ms per MD step at this sampling).
  Since 2026-11-11 a run can carry the members along; see the top of this
  file.
- The pipeline's own 100,000-step exploration logs show 52 ms per step for the
  169-atom system (three jobs sharing the GPU, 87 min per run).
- The thermostats differ (Nose-Hoover in LAMMPS, CSVR in omniMD); this does
  not affect the cost per step. The pipeline's 300 K bulk runs are NPT; see
  the constant-pressure comparison above.
- These systems are bound by per-step latency, not arithmetic. What made
  them fast here: one launch for all 25 embedding nets and one fused
  forward-and-backward kernel for all five fitting nets (169 atoms, float32
  compressed: 1.41 to 0.67 ms per evaluation).

# Water benchmark rerun with the single-launch kernels, 2026-11-10 (r2)

`omnimd-gpu-rtx4090-2026-11-10-r2.csv`, same protocol as the table below.

| atoms | fp64 | fp64 compressed | fp32 | fp32 compressed |
|---:|---:|---:|---:|---:|
| 192 | 2.07 | 1.05 | 0.70 | 0.63 |
| 1,536 | 12.4 | 5.88 | 2.38 | 1.81 |
| 12,288 | 95.7 | 44.2 | 16.0 | 11.9 |
| 98,304 | 763 | 352 | 128 | 94.8 |

The machine ran about 10% slower during this run than during the morning run
below: the morning build, rebuilt and alternated with the new one, also takes
11.6 ms at 12,288 atoms in float32 compressed (10.4 in the morning). At equal
conditions the new build is faster at 192 atoms (float64 2.77 to 2.07 ms,
compressed 1.65 to 1.05) and within 1.5% elsewhere. Agreement with the DeePMD
reference is unchanged.

# Fused embedding, compression and DeePMD compressed baseline, 2026-11-10

Same card, model and frames as below; ms per energy/force/virial evaluation.
DeePMD rows are LAMMPS `pair_style deepmd` (uncompressed from 2026-11-09,
compressed from `deepmd-3.1.3-lammps-compressed-2026-11-10.csv`, models from
`compress_deepmd.py`). omniMD rows are `omnimd-gpu-rtx4090-2026-11-10.csv`:
10 to 100 in-process evaluations each; "compressed" is `--compress 0.5`
(piecewise quintic embedding tables, step 0.01).

| atoms | precision | DeePMD | omniMD | speed-up | DeePMD compressed | omniMD compressed | speed-up |
|---:|---|---:|---:|---:|---:|---:|---:|
| 192 | fp32 | 10.4 | 0.70 | 14.9× | 7.58 | 0.69 | 11.0× |
| 1,536 | fp32 | 13.1 | 2.18 | 6.0× | 8.94 | 1.64 | 5.5× |
| 12,288 | fp32 | 66.1 | 14.1 | 4.7× | 32.5 | 10.4 | 3.1× |
| 98,304 | fp32 | error | 118 | — | error | 84.9 | — |
| 192 | fp64 | 11.4 | 2.77 | 4.1× | 8.57 | 1.65 | 5.2× |
| 1,536 | fp64 | 41.9 | 11.8 | 3.5× | 20.2 | 6.12 | 3.3× |
| 12,288 | fp64 | 293 | 90.4 | 3.2× | 118 | 40.0 | 2.9× |
| 98,304 | fp64 | error | 699 | — | error | 329 | — |

The omniMD time of 12,288 atoms in fp32 was written 14.2 here (and in the
README) until 2026-11-22; its row in the CSV has 14.149 ms.

- Changes since 2026-11-09:
  - The embedding net runs as one fused kernel (12,288 atoms fp32: embedding
    stage 11.0 → 5.3 ms).
  - Optional compression replaces it by tables (5.3 → 1.5 ms; fp64 53 → 7 ms).
  - Neighbor selection follows DeePMD-kit 3.
- Accuracy against DeepMD-kit CPU float64 `DeepPot` (192 and 1,536 atoms):
  omniMD fp64 energy is identical with and without compression; the largest
  force difference is 2e-17 eV/Å exact and 9e-16 eV/Å compressed. fp32 forces
  are within 6e-9 eV/Å in both modes. DeePMD's own compressed accuracy was not
  measured.
- Remaining cost at 12,288 atoms, fp32 compressed: force/virial kernel 4.0 ms,
  descriptor 1.9, embedding tables 1.5, neighbor list 1.3, fitting 0.9.
- LAMMPS rebuilds its neighbor list every ~13 steps; omniMD rebuilds on every
  evaluation. At 98,304 atoms LAMMPS stops with a TorchScript runtime error in
  every mode (probably out of memory; not verified).

# GPU se_e2_a and LAMMPS baseline, 2026-11-09 (same card, model and frames)

ms per energy/force/virial evaluation. DeePMD LAMMPS rows are `pair_style deepmd`
NVE loop time per step (`deepmd-3.1.3-lammps-2026-11-09.csv`); omniMD rows are the
in-process GPU evaluator, `omnimd-native-gpu-eval --precision P --bench K`
(`omnimd-gpu-rtx4090-2026-11-09.csv`, stage times and errors in the `.json`).
omniMD float32 runs the networks in float32; geometry, the B accumulation,
forces and virial stay float64.

| atoms | DeePMD LAMMPS fp64 | omniMD GPU fp64 | speed-up | DeePMD LAMMPS fp32 | omniMD GPU fp32 | speed-up |
|---:|---:|---:|---:|---:|---:|---:|
| 192 | 11.4 | 3.52 | 3.2× | 10.4 | 1.01 | 10.3× |
| 1,536 | 41.9 | 15.7 | 2.7× | 13.1 | 2.86 | 4.6× |
| 12,288 | 293 | 117 | 2.5× | 66.1 | 20.4 | 3.2× |
| 98,304 | error | 929 | — | error | 175 | — |

- Accuracy against DeepMD-kit CPU float64 `DeepPot` (192 and 1,536 atoms): omniMD
  float64 energy is identical and the largest force difference is 2e-17 eV/Å. In
  float32 the force error is at most 5.4e-9 eV/Å. At 12,288 and 98,304 atoms,
  float32 is within 8.8e-9 eV/Å of omniMD float64.
- LAMMPS rebuilds its neighbor list only every ~13 steps (2 Å skin), while omniMD
  rebuilds on every evaluation. The comparison therefore slightly favors DeePMD.
- At 98,304 atoms LAMMPS stopped with a TorchScript runtime error in both
  precisions. This is probably out of memory, but that has not been verified.
- Milestone M2 (12k atoms fp32 ≥ 1.0× DeePMD) is met: 3.2×.

# W1 baseline, 2026-10-29 (RTX 4090 24 GB, Windows 11 host)

Water `se_e2_a` (sel [46, 92], embedding [25, 50, 100], fitting [240, 240, 240]),
same parameters in both engines. Raw rows: `deepmd-3.1.3-rtx4090-2026-10-29.csv`,
`omnimd-rtx4090-2026-10-29.csv`. Times are ms per energy/force/virial evaluation.

| atoms | DeePMD GPU fp64 | DeePMD GPU fp32 | DeePMD CPU fp64 (8 thr) | DeePMD CPU fp32 (8 thr) | omniMD CPU fp64 (1 thr) | omniMD CUDA fp64 |
|---:|---:|---:|---:|---:|---:|---:|
| 192 | 39.9 | 36.7 | 128 | 79.5 | 299 | rejected |
| 1,536 | 68.8 | 39.0 | 1,111 | 691 | 4,599 | rejected |
| 12,288 | OOM | not run | n/a | n/a | n/a | rejected |
| 98,304 | OOM | not run | n/a | n/a | n/a | rejected |

DeePMD is the Python `DeepPot` route (PyTorch backend, DeepMD-kit 3.1.3,
`ghcr.io/deepmodeling/deepmd-kit:3.1.3_cuda129`). GPU peak allocator memory was
128 MB at 192 atoms and 1.97 GB at 1,536 atoms. CPU cases above 1,536 atoms were
not run by design.

## Findings

1. **omniMD CUDA cannot run a production-size model.** The CUDA subset requires
   embedding width ≤ 64 and descriptor width ≤ 128; this model has 100 and
   1,600. There is no GPU comparison point yet. Plan item I-3 (batched GEMM, no
   width limits) in W5–W7 has to close this gap before M2.
2. **omniMD CPU is 2.3× (192 atoms) to 4.1× (1,536 atoms) slower than DeePMD
   CPU** in float64. omniMD runs single-threaded against DeePMD's 8 threads, so the
   I-7 target (≤ DeePMD CPU at equal threads) looks reachable at 192 atoms. The
   ratio grows with size, which fits the brute-force neighbor search (I-1).
3. **DeePMD's Python route stops at 12,288 atoms.** `DeepPot` ran out of GPU memory
   even at batch size 1. The large-system baseline must come from LAMMPS
   `pair_style deepmd`, which uses its own neighbor list.

## Not measured yet

- **LAMMPS `pair_style deepmd`:** every case failed in this run because the image
  runs as root and Open MPI refuses that. The script also handed LAMMPS a relative
  log path. Both are fixed; see the 2026-11-09 table above.
- **DeePMD fp32 at 12,288 and 98,304 atoms:** the Docker Desktop VM went down
  during the fp32 12,288-atom DeepPot case and the run ended there.
- **Compressed DeePMD models** (`dp compress`), which the W1 row of the plan lists,
  were not built yet.
- **Rerun command once Docker is back:**
  `bench_deepmd.py cases results/deepmd-3.1.3-lammps-<tag>.csv --skip-deeppot`.

omniMD timings come from the CLI. They subtract the fastest one-frame run from
the fastest K-frame run (3 repeats) and include per-frame JSON parsing.
