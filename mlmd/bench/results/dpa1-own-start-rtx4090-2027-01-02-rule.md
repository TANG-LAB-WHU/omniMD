*This is a copy. Six passages that have to do with the use of the computer have been replaced and are marked with brackets; nothing else differs. The original has the sha256 96b4ad2a64986a617a2784c6c815379c0ea9baedf8bc52a9cb1d0d37f00d2340.*

# dpa1 trained by omniMD from its own start, against DeePMD-kit (rule)

By the assistant, 2026-12-31, from the lead's decisions, `../lead-decision-next-units-20261231.md` (section 2), `lead-review-20261231/decision.md` with its `answers-2.md`, and `lead-review-20261231/delivery-3/word.md` with `level.md`. **No run of either program has been made on the card for this.** Fourth version, mended by the lead's list of the same day (`lead-review-20261231/delivery-3/mends.md`) and by the last one after it (`lead-review-20261231/mended-3/mends-last.md` and `point-4.md`). The third, for three cases, is in `before-lead-review/`; who read what is in `readers.md`, `readers-second.md` and `readers-last.md`.
The lead read the finished draft on 2026-12-31 (sha256 54453c63...) and closed it as `RULE.md`, by the hash that `lead-review-20261231/closing/closing.md` names. Between the two only the title, this paragraph, one sentence in section 5 and two in section 6 were changed, no number of the draft and no script. **Nothing of it runs on the card before that.**

Known before: from DeePMD-kit's start model and in its order of the frames, omniMD's training of dpa1 without attention layers follows DeePMD-kit's in the cases W and H used here (`bfe507a`, 2026-12-31). What an own start adds is the networks, the statistics and the order of the frames.
M1 asked the same of se_e2_a with four seeds. Its rule said "missed" of two equal programs in 39 to 52 % and "met" in less than 0.2 %. This rule is made so that this does not happen again; how far that holds is in section 6.

## 1. Question

With the same frames, settings and number of steps: are the test errors of models that omniMD trains from its own start as good as those of DeePMD-kit's models? "As good" means: the geometric mean over the seeds is less than the margin times DeePMD-kit's, shown with 95 % confidence for each error (section 5 takes the bound at 96.5 % so that this is what comes out).
The margin is **1.10** for all four errors. It is M1's, and was not chosen by what the card can pay for.

## 2. Cases and settings

W and H of the replays (`../p4-dpa1-20261227/replay/RULE.md`, section 2, and its requests), with their settings and training frames; float64; one frame a step; statistics over all training frames; no validation during the training.

| | W, water | H, apatite, also with CO2 and water, and five other calcium minerals |
| --- | --- | --- |
| Steps | 40,000 | 20,000 |
| Training frames | 320 | 171 |
| Judged errors | energy, force | energy, force |
| Test frames | 80, other frames of the simulation it was trained on (data_3, below) | 83, of the systems it was trained on |

**What W's test frames are.** data_0 to data_3 of DeePMD-kit's water example are shuffled frames of one simulation. A frame of data_3 has its nearest training frame at 0.30 Å in the middle (root mean square over the atoms; 0.01 to 0.51 Å), as near as the training frames are to one another (0.25 Å), where any two are 2.05 Å apart. So W's test errors say how a model does between the frames it learned, not in water it has not seen (`frames-w/near.py`, `near.txt`). Both programs have the same frames, so the comparison stays fair.

**Case C of the replays is not in this rule** (the lead, `decision.md`, sections 1 and 2): after its 5,000 steps DeePMD-kit's own models have hardly learned the forces, 0.75 and 0.82 against 0.87 eV/Å for zero forces, so "as good" would say almost nothing. Its start is still looked at in the first check.

**Seeds:** k = 201, 202, ... for both nets, 10 k for the training, in both programs. Equal seeds do not give equal networks in the two programs, so the seeds are not pairs. Within a program the fitting nets of W and H come from the same random numbers for the same k, so the errors of the two cases may move together; section 6 has lines for that. Seeds 1, 2 and 9 are not used: DeePMD-kit's errors for the first two are known. Seeds 101 to 116 were trained on the CPU by a third program (section 6) and are not used either.

**Differences that stay:** the random numbers of the networks; the order of the frames (section 3); DeePMD-kit has the prefactors of the loss in float32, omniMD in float64 (up to 6e-8, the user's decision of 2026-12-22).

## 3. What was compared on the host before any run

By `host/compare.py`, without the card; result `host/compare.json`, commands `host/commands.sh`. omniMD's start models come from `host/fresh`, which makes the same library calls as the trainer; DeePMD-kit's from `get_model` in its image on the CPU. A reader recomputed the numbers with programs of their own (`reader-host/`); what is theirs is marked.

- **Statistics and energy bias** of the same frames: the widths differ by at most 8e-17, the biases by at most 4e-15 of the largest. Limits 1e-12 and 1e-9.
- **Initial networks,** 64 seeds of each program in W and in H: the numbers of every array, and the size of the array from seed to seed; 17 arrays with 33 tests in W, 18 with 35 in H. Smallest p 0.027 (W) and 0.015 (H); the limit for the tests of a case together at 1 % is 3e-4. These are not two results: the fitting nets of W and H are the same numbers in each program.
  **What the tests can see** (the reader): in one array alone, with 90 %, a spread that is larger by about 0.4 % in the largest array (385,920 numbers a model), 6 % at 240 numbers, 17 % at 25, 31 % at 8; the single number of the output bias is practically not tested. The planted 2 % is seen only because it was planted in all arrays at once. Against the distributions that both programs mean to draw from, neither shows a departure (the reader).
- **The judged runs of DeePMD-kit draw their networks on the card,** where torch has another stream for the same seed. Of those only three sets exist (seeds 1, 2 and 9). They agree with omniMD's 64 (smallest p 0.064), but three sets would show gross differences only: 20 % at 240 numbers, a factor of 2 to 3 at 8 to 16. The first check of section 4 closes this.
- **Seeds beside one another:** no correlation at any shift between the networks of k and k + 1 in either program (largest 0.007, chance gives 0.009; the reader). omniMD's streams for all seeds of this rule, the control and both checks among them and k up to 640, start at least 3e12 draws apart (`streams.txt`), where the longest use is 1e6.
- **Order.** It has no limit, because it differs by design:
  - omniMD: one shuffled pass over all frames after the other. Worked out by a copy of the trainer's shuffle that was read from the source and agrees with its two pinned examples; no run records it.
  - DeePMD-kit: a system is drawn by its number of frames, with replacement. Four workers take the steps in turn, and each goes through every system in a shuffled pass of its own, a new one when it is used up. After 4 times the number of all frames (1,280 steps in W, 684 in H) everything starts anew. Found from the records of DeePMD-kit's own sampler for the replayed trainings and held against all of them, seeds 1 and 2 of each case (`loader.py`, `loader.txt`): of the 1,122 passes in W and 2,730 in H none holds a frame twice. With an epoch one step longer about a quarter to a half do, with three workers or none four in five or more, so the count can tell. The shares of the systems agree with their numbers of frames (p 0.14 to 0.70).

| | W | H |
| --- | --- | --- |
| Visits of a frame, even share | 125 | 117 |
| DeePMD-kit, least to most | 116 to 135 | 93 to 128 |
| omniMD | 125 | 116 to 117 |
| A frame comes again after fewer than 20 steps, DeePMD-kit / omniMD | 5 % / 0.2 % | 9 % / 0.7 % |
| Steps of the rarest system (CaO), DeePMD-kit / omniMD | - | 518, 548 / 585 |

  Both programs visit the systems in proportion to their frames; no frame is left out in the last tenth of a run.

**What was changed on the way.** `host/criteria-before.sha256` names the scripts as they were before the first number: `compare.first.py`, and `dp_fresh.py` twice, because its first version (`dp_fresh.first.py`) failed at the first call and one line was changed before it had written any model. The first go then failed one check (`compare.first.json`), and it was the check that was wrong: it held a start model made on the CPU against one made on the card. `compare.py` holds seed 9 against the start model that `dp --pt train` made on the CPU on 2026-12-28 instead, equal to the last bit. That check and the one of the three sets from the card were written after the first numbers were known; the limits are the old ones. The head of `dp_fresh.py` still names the wrong check.

## 4. Runs

**First check, once the rule is closed.** It is no judged run.
- For seed 201 of W, H and C omniMD's trainer with one step at a rate of 1e-30. Its model must equal the one that `host/fresh` makes from the same request, every number to 1e-15 of the largest of its array. This shows that the networks, widths and biases of section 3 are the trainer's; the order it does not show.
- `get_model` on the card with W's and H's request, no training: the seeds 1, 2 and 9, whose networks must equal those of the start models that `dp --pt train` made on the card for the replays, every number to 1e-15 of the largest of its array; and 64 seeds (101 to 164), with the tests of section 3 and their limits against omniMD's 64.
- **If one of the two comparisons for equality fails,** the start of omniMD's trainer, or of DeePMD-kit's, is not what section 3 speaks of. What was wrong is written down and mended, section 3 is made again with the same limits, and the rule is closed anew with new hashes.
- **If the tests on the 64 models fail** and no fault is found, they are made once more with the seeds 501 to 564 of both programs, only for the arrays that failed, with 1 % shared by their tests. If no array failed but the pattern of arrays that repeat one another differs, it goes to the lead.
- No judged run starts before all of this has passed. If anything fails a second time, the rule is not carried out and goes to the lead. A check that did not come to its end has not failed: what is missing of it is made again by section 8, without any of this.

**First part:** 20 seeds of each program in each case, 6.2 h. It starts after the first check without a further word. The seeds count as judged runs later. When all of them are there and the driver's log has been asked for their whole time, `run/scatter.py` reads the test errors. It first counts the runs that are not finite; if they stop the rule, it writes that sentence and nothing else. Otherwise it writes the scatter of the logarithms of each error, for each program and together, the plan, and one of the sentences of `after_first()` in `verdict.py`. If a run of DeePMD-kit is not finite and the second part starts all the same, it does not say so; that comes with the result.
- **The scatter of an error** is the root mean square of the two programs' standard deviations over their finite runs.
- **The plan** (`plan()`): the chance that an error comes out as good if the programs are equal is Phi(ln m / (s sqrt(2/n)) - t), with its margin m, its scatter s, n seeds a program and the 96.5 % point t of Student's distribution with 2n - 2 degrees of freedom; the chances of the four errors are multiplied. Every number of seeds from 20 on is tried in both cases, with the minutes of section 7: the shortest time that reaches 0.93, or, if none does within the hours, the largest chance within them.
- **The hours** for all seeds, the first part among them (`plan_up()`): **14; if the chance is then below 0.85, 21; if it still is, 28.** The scatter alone decides, and no word is needed.
- **The second part starts** if the chance is 0.85 or more, every run of omniMD is finite, and DeePMD-kit has at most 3 in a case that are not. It needs no further word. It makes the seeds that are missing. The numbers are then fixed by the hash of `plan.json` and not worked out again, whatever happens.
- **The end after the first part:** the chance is below 0.85 with 28 h too, or a run of omniMD is not finite, or more than 3 of DeePMD-kit's in a case are not. There is no verdict, with one exception: **if omniMD has more runs in a case that are not finite than chance allows (section 5; over the 20 seeds 7 against none), the verdict of the rule is "worse", for that reason alone,** and the sentence says so and names the case (the lead, `answers-2.md`; the errors are not judged then either). All scores are opened and published as "not judged", the number of runs of each program that were not finite in the first sentence, and none of these seeds is judged later. Fewer cases, another margin or another control are a new rule with new seeds.

**Control,** last: 20 seeds of omniMD (k = 1001 to 1020) in each case with **a quarter of the steps** (10,000 and 5,000), the learning rate falling in 50 stages as always. It is seen in a case if in one and the same error the lower bounds against omniMD's own judged models **and** against DeePMD-kit's are both above 1, at 5 % for the case (`control_margin()`). A run of the control that is not finite is left out and named; with fewer than 15 others the control is not seen.
**What a quarter of the steps costs:** in H, 2.3 to 7.7 times the energy error and 1.9 to 2.5 times the force error of the same three seeds at 20,000 steps, by the third program on the CPU (`cpu-trainer/`, `decision.md`). In W nobody has measured it; that the control is seen there is an assumption, for which section 6 has an estimate. Section 6 says what follows if it costs less.
The control shows that the whole way, from the request to the verdict, sees a training that is plainly worse. How small a difference the rule sees is what section 6 says, not the control.

**Order of the runs:** blocks of four seeds. In a block comes W, then H; in each the trainings go in batches (section 8) of one program, two seeds of W or four of H, the two programs in turn, and in every second block omniMD first. A case that has its number is left out, and its last block may be shorter. Then the control, then the scores that are still missing, then `dp test`.

**Scores:** every final model by `omnimd-native-gpu-test`, never a snapshot; those of the first part before the plan, all others after the last training. The energy error is the root mean square over all test frames of the case of the error of the energy per atom, the force error that over all force components of these frames (`energy_rmse_per_atom` and `force_rmse` of "all"), for both programs by the same tester.
**`dp test`** comes last, for the first seed of each case whose two models are finite, both models, on the CPU. It prints "agrees" or "differs". If a value is more than 1e-6 of itself apart, the case is held and there is no verdict yet. The judge then writes no ratio of the programs and no verdict of any case; of the held case it writes `dp test` over omniMD less 1 for each system and error, no value. The lead ends the hold in a dated amendment (`run/HOLD-OVER-W.md` or `-H.md`) that names the cause and the evidence, before the verdict is formed; if the cause is a fault, section 8 says what follows.

**Until the verdict nobody opens** `run/work/runs`, `run/work/closed` and `run/work/dp-test`: the scores, the learning curves, the trainers' and testers' logs, `summary.json`. The driver:
- says "done" of a judged or control run and no more, also if it was not finite, and gives times only of whole batches. A run that ended early for that reason is followed by a pause until the time that the finished runs of the same program, case and length took in the middle (the driver's estimate, while there is none). What can still tell is a locked file, a full disk, a restart or an entry of the display driver, of the harmless kind too, in the time of such a run or of its pause (`readers-last.md`, "Not mended"). The record of the scores and of `dp test` names no single run;
- of a program that failed it repeats at most the last three lines that hold "training stopped", "Error" or "CUDA_ERROR", with "#" for every number, and no line that speaks of numbers that are not finite;
- prints no error, no mean, no ratio and no sign of one.

If somebody does see one, it is said with the result.

## 5. Verdicts

For each error, on the logarithms, omniMD less DeePMD-kit, by Welch's t (`verdict.py`, the same file that the simulation uses): the **upper bound** at one-sided 96.5 % for this error alone; the **lower bound** at one-sided 1 - 0.04/4 = 99 %.

| An error is | if |
| --- | --- |
| as good | its upper bound is below its margin |
| worse | not as good, and its lower bound is above 1 |
| not decided | neither |

"Worse" means worse by some amount that chance does not explain, not worse by more than the margin. If all four errors are truly 5 % worse, each is within the margin, and still "worse" is the most frequent verdict of the rule, since one error is enough for it (section 6).

**For a case the first line that holds counts:**

| A case is | if |
| --- | --- |
| no verdict | a run is missing, or `dp test` holds it |
| worse | an error is worse, or omniMD has more runs that are not finite than chance allows |
| not decided | omniMD has a run that is not finite, or DeePMD-kit more than one in six, or the control of the case is not seen |
| as good | every error is as good |
| not decided | otherwise |

**All together, which is the verdict of this rule:** "no verdict" if a case has none; else "worse" if a case is worse; else "as good" if both are; else "not decided". The cases are shown as parts of it. A single case that is "as good" is quoted only in one sentence with the verdict of all.

- **Levels.** "As good" needs no correction for four errors, since all must pass. The bound is taken at 96.5 % and not at 95 % for two reasons: the first 20 seeds are used twice, for the number of seeds and in the verdict, and omniMD alone may have a tail of bad seeds, which 8 or 16 seeds cannot tell. With such a tail an error exactly at its margin would be called good in 5.7 to 6.7 % at a bound of 95.5 %, which was the level before (`lead-review-20261231/delivery-3/level.md`, decided before the scatter of W was known). These two numbers were worked out with W's scatter put at 0.10 and 0.065; section 6 gives the chance with the measured scatters. "Worse" needs one error: by Bonferroni at most 4 % for all four together, and 1 % for the runs that are not finite.
- All ratios, both bounds, the logarithms of all seeds and their skewness in each program are shown. If the lower bound is above 1 and the error is as good, the small difference is said in the same sentence. If omniMD is better, that is shown and claims nothing.
- **Not finite** is a judged run whose loss, model or test error is not a finite number. Both trainers stop by themselves with words of their own for it (DeePMD-kit's "NaN detected at batch" was seen in a run on the CPU with an absurd rate, `run/nan-check/`; omniMD's "nonfinite loss at step" is read from its source). **It is its result and is not repeated.** Only an entry of the display driver in its time or found right after it, or what kept it from being complete (a restart of the machine before it has ended, a file that stayed locked, a full disk), makes it a run that was broken off (section 8); if the driver's log gives no answer after it, the job ends and the result stays. Of every run that was set aside it is said whether it had ended for its numbers: by the judge with the result, and if the rule ends without the judge, by `set_aside()` of `run/judge.py`, called by hand when the scores are opened. It has no logarithm and is left out of the means. More than chance allows: Fisher's exact test, one-sided, p below 0.01/2 in a case; against none of DeePMD-kit's that takes 7 runs of 20 to 26 seeds and 8 of 27 to 400. The same count ends the rule with "worse" after the first part (section 4). A run with a large but finite error stays in.
  Leaving such a run out flatters the program that has it. For omniMD one is therefore enough to rule out "as good". DeePMD-kit's do not rule it out, since leaving them out makes the comparison harder for omniMD, unless there are so many that the means say little. The other way round they can make omniMD look worse than it is: if runs of DeePMD-kit were not finite, their number is said in the same sentence as "worse" too.
- **The claim,** only if all is as good, in these words and with nothing left out: **"Trained from its own start, in float64 and without attention layers, omniMD's dpa1 models have, after 40,000 and 20,000 steps, test errors that are, in the geometric mean over the seeds and with 95 % confidence for each error, less than 10 % above those of DeePMD-kit's models trained with the same frames, settings and numbers of steps, in the two cases of the rule: water, tested on other frames of the simulation it was trained on, and apatite with other calcium minerals, tested on frames of the systems it was trained on."** If runs of DeePMD-kit were not finite, their number is said with it.

## 6. How often the rule says what

`simulate.py`, the whole way from the first part to the verdict with its control, by the functions of `verdict.py`; 20,000 repeats a line and 60,000 for the lines on one error exactly at its margin, one start value each; `simulate.json`, table by `fill.py`. **All shares are of all repeats,** so that the last three columns and what the plan has stopped add up to 100 %.
The way of counting first gave back known numbers (`calibrate.py`): M1's 39 and 52 % "missed" and 0.2 % "met", and the lead's 19 and 43 seeds. Two readers wrote programs of their own for the older versions and found the same numbers. For this version, set to the level 0.955 that the lead had then, `again.py` repeats 44 lines of the lead's own simulation (`lead-review-20261231/nights.txt`, `wider.txt`): 43 of 44 are the same to the last digit given there, and the largest difference of a share is 0.08 percentage points.

**Where the scatters come from** (standard deviation of the logarithm, energy and force):
- **W: 0.119 [0.092, 0.174] and 0.085 [0.066, 0.124],** 90 % intervals, from 16 trainings of dpa1 with the frames, settings and 40,000 steps of W on the CPU (`scatter-W/`, the lead's `answers-2.md`): 8 from omniMD's starts and 8 from DeePMD-kit's networks in its kind of order, 14 degrees of freedom. The program is that of H but for one thing: W's request has `use_tebd_bias: false`, so its copy (`scatter-W/dpa.py`) does not train the bias of the type embedding, which H's copy trains, as H's request asks. This was mended before any of the 16 trainings began; before the first of them the mended program was held against omniMD's replay W-s1-same over 5,000 steps: the model after them agrees to 5e-9 of the largest number of every array, the forces of the learning curve to 3.3e-7, and its energies to 1e-6 of themselves but for 15 steps whose energy error is small, which are at most 4.3e-9 eV an atom apart (`check-W.json`, `check-W-steps.json`). The first limit on the energies had refused four of these; the author widened it after that was seen, and the lead accepted that before the second check had ended (`check-W.first.json`, `lead-review-20261231/delivery-3/word.md`). Beside it, not pooled, stand 0.10 and 0.065 from M1's water: the same 320 and 80 frames and 40,000 steps, four seeds a program, but se_e2_a and not dpa1.
- **H: 0.22 [0.18, 0.30] and 0.104 [0.083, 0.140],** 90 % intervals, from 24 trainings of dpa1 with the frames, settings and 20,000 steps of H on the CPU (`scatter-H/`): 8 from omniMD's starts by a reader, 8 more from omniMD's and 8 from DeePMD-kit's networks in its kind of order. The program that trained them is a third one, neither of the two; that it computes the same as the replays was shown in case C, by the errors of one training of 5,000 steps (to 4e-13, `scatter-H/job.txt`), not in H. Each set has its own mean, 21 degrees of freedom. The means, and which set is better, nobody has looked at (`scatter-H/scatter.py` says scatters only).

**The pooled scatter of H's energy is 0.219, not above 0.25, so all four margins stay at 1.10,** as the lead had fixed before the 16 trainings were made.
The energies of the three sets scatter by 0.246, 0.096, 0.273; if they had one scatter, sets at least this unlike would come in 4 % of the cases (Bartlett's test), and the first two, which are of the same kind, in 2 % (F test, two-sided). Why the second set scatters less is not known. The interval above assumes one scatter and is probably too narrow. If the two kinds of start counted the same, as in the plan, and not each set, the scatter would be 0.234, on the same side of 0.25.
**A tail of bad seeds** (skewness above 0) in the same order of the sets: energy -0.10, +0.31, -0.33, force +1.81, -0.04, -1.17. Eight draws of a normal give -1.0 to +1.0 in 90 % of the cases, eight of the tail that section 6 simulates -0.1 to +1.9. So three of these six say nothing; the energy's -0.33 (DeePMD-kit's set) lies outside the range of the tail, the force's +1.81 (omniMD's first set) outside that of the normal, and its -1.17 (DeePMD-kit's set) outside both. H's three sets do not settle whether there is a tail. W's two sets, omniMD's starts and DeePMD-kit's networks, have energy +0.03, -0.28, force +0.40, -1.12; they were not known when the lead wrote how the level is chosen, by the scatter alone (`lead-review-20261231/delivery-3/level.md`). The level of the upper bound was chosen without regard to any of them (section 5; `scatter-H/scatter.txt`, added on the lead's word after the scatters were known).

**The control** is put at the losses "as estimated": 21 % in the energy and 60 % in the force of W, 2.3 and 1.9 times in H, the least that was seen there. For W it is a power law through one training of dpa1 with 200 steps (the replays' `W-try`, seed 9: 2.1 and 6.0 times the errors at full length); nobody has measured a quarter.

| Scatter of the logarithms | Truth | Second part starts | **As good** | Worse | Not decided | Hours of the seeds |
| --- | --- | --- | --- | --- | --- | --- |
| measured | equal | 100 / 100 | **89.7 / 89.2** | 2.2 / 2.1 | 8 / 8.6 | 21.2 / 21.0 |
| measured, all alike | equal | 98 | **88.7** | 1.9 | 7.7 | 20.6 |
| measured | all 5 % worse | 100 / 100 | **14.5 / 21.5** | 65.9 / 51.7 | 19.4 / 26.7 | 21.1 / 21.0 |
| measured, all alike | all 5 % worse | 98 | **30.5** | 43 | 24.8 | 20.6 |
| measured | all 10 % worse | 100 / 100 | **0 / 0.1** | 99.9 / 99.7 | 0 / 0 | 21.1 / 21.1 |
| measured, all alike | all 10 % worse | 98 | **0.9** | 97.6 | 0 | 20.7 |
| measured | all 20 % worse | 100 / 100 | **0 / 0** | 99.8 / 99.8 | 0 / 0 | 21.1 / 21.0 |
| measured | energy of H 20 % worse | 100 / 100 | **0 / 0** | 99.8 / 99.8 | 0 / 0 | 21.2 / 21.1 |
| measured, forks within it | equal | 94 / 95 | **82.1 / 82.9** | 2.1 / 1.9 | 10.2 / 10.1 | 19.5 / 19.3 |
| measured, both skewed | equal | 95 / 95 | **82.9 / 82.1** | 1.9 / 2 | 9.7 / 10.7 | 19.5 / 19.2 |
| measured, omniMD's skewed | equal | 97 / 97 | **86.1 / 86.5** | 1.5 / 1.2 | 9.5 / 9.3 | 20.3 / 20.1 |
| measured, forks on top | equal | 36 / 39 | **27.2 / 29.3** | 0.9 / 0.8 | 7.5 / 8.8 | 13.4 / 14.0 |
| measured, control's scatter 1.5 times | equal | 100 / 100 | **89.5 / 89.3** | 2.1 / 2.1 | 8.3 / 8.5 | 21.2 / 21.0 |
| measured, W's 1.3 times | equal | 91 / 91 | **79.6 / 79.4** | 2.1 / 2 | 9 / 9.1 | 23.8 / 23.6 |
| H at the lower end | equal | 100 / 100 | **89.9 / 89.9** | 2.2 / 2.2 | 7.9 / 7.9 | 16.9 / 16.9 |
| H at the upper end | equal | 67 / 68 | **57 / 57.7** | 1.5 / 1.5 | 8.5 / 8.3 | 20.0 / 20.0 |
| W at the upper end | equal | 69 / 70 | **59.3 / 59.2** | 1.7 / 1.6 | 7.6 / 8.9 | 20.5 / 20.5 |
| W and H at the upper end | equal | 8 / 10 | **6.2 / 7.7** | 0.2 / 0.2 | 2 / 2.4 | 8.1 / 8.5 |
| H at the upper end, forks within it | equal | 64 / 66 | **52.4 / 53.4** | 1.6 / 1.4 | 10.4 / 10.7 | 18.0 / 18.1 |
| H at the upper end, both skewed | equal | 64 / 66 | **51.9 / 52.8** | 1.3 / 1.4 | 10.7 / 11.3 | 17.9 / 17.9 |

Each pair of numbers: errors independent / those of a case moved alike by the seed. "All alike": one draw a seed for all four errors. "Lower" and "upper end": of H's 90 % intervals, both errors at once. "Forks": one seed in ten comes from a normal three times as wide, within the scatter or on top of it. "Skewed": a tail of bad seeds, skewness 2.

- **The condition of 80 %** (equal programs come out as good) holds at the measured scatters: 89 to 90 %, and 82 to 83 % with tails in both programs. If all four errors move together it is 89 %. **At the upper end of H's interval it is 57 to 58 %, with tails there too 52 to 53 %; at the upper end of W's it is 59 %, and at both upper ends 6 to 8 %.** The rule may then end after the first part without a verdict, and says so before anybody has seen a comparison. The lead has accepted that for H's normal scatter (`decision.md`, section 3) and, in closing the rule, for W's too. Taken over what the trainings leave open about the true scatters, and not at the measured ones, equal programs come out as good in 78 to 79 % (the lead's own simulation with normal and independent errors, `lead-review-20261231/closing/`, where `closing.md` names its hashes). If one seed in ten forks on top of the measured scatter, so that the true one is larger than all that was seen, it is 27 to 29 %, and the plan stops the rule in 61 to 64 % of the repeats.
- **If the control costs less:** with half of the estimated loss in W 89 to 90 %, with 15 % in every error 89 to 90 %, with 10 % 81 to 85 %, with 5 % 14 to 21 %. With 1.5 times the scatter of the full runs 89 %.
- **Runs that are not finite:** if one run of omniMD in a thousand is, "as good" comes out in 76 % instead of 89 to 90 %, with one in two hundred in 40 %. In the first part alone one such run ends the rule without a verdict: a chance of 4, 18 and 33 % if one run in a thousand, in two hundred, in a hundred is not finite. None has been seen in the replays.
- **5 % worse** in all errors is "as good" in 14 to 22 % and "worse" in 52 to 66 % (all alike: 30 % and 43 %). It is as good by section 1, and yet "worse" is its most frequent verdict: such a verdict does not say that the margin was passed. 10 % worse in all is "as good" in at most 0.9 % and 20 % worse in all in none of the repeats.
- **One error exactly at its margin, the others equal,** is itself called good in 2.4 to 3.7 % of all repeats, that is 3.5 to 3.7 % of the times the second part starts (meant: at most 5 %); if omniMD's scatter alone has a tail of bad seeds and is as large as DeePMD-kit's, in 4.5 to 5.2 % of all, the most in W, which has the fewest seeds; if such a tail also makes omniMD's scatter the larger one, in more. Such a tail makes the verdict kinder to omniMD; the skewness is shown for that reason. The bound was moved from 95.5 to 96.5 % for this reason, before W's scatter was known (`lead-review-20261231/delivery-3/level.md`).

## 7. Time on the card

Minutes for a seed of both programs: 11.6 (W) and 5.3 (H) of training, from the replays, and what goes with them: 43 to 44 s from one program to the next where the driver takes two looks (measured in the replays), **13 s from one training to the next inside a batch, which is expected: the driver's questions were measured without a program on the card, the whole gap was not,** and 2 s a score. With the batches of section 4 that makes 12.6 and 6.1. These are times of planning, no results.
The questions between two trainings of a batch take 13.3 to 13.7 s, 13.4 s in the middle, the 10 s after a program among them (`run/thirteen.py`, 2026-12-31, ten times, 10 of them [Replaced in this copy, and the hour left out: with the computer free], so that all was asked; no program on the card, other work on the processors beside it). A training's own start is in the times of the replays.

| H's scatter, known, W as in section 6 | Chance | Seeds W, H | Hours of the seeds |
| --- | --- | --- | --- |
| 0.15, 0.07 | 0.901 | 37, 61 | 14.0 |
| 0.176, 0.083 | 0.930 | 41, 91 | 17.9 |
| 0.219, 0.104 | 0.906 | 42, 119 | 20.9 |
| 0.25, 0.11 | 0.930 | 45, 169 | 26.6 |
| 0.295, 0.14 | 0.875 | 43, 186 | 27.9 |
| 0.35, 0.15 | 0.770, the end | 39, 194 | 27.9 |
| 0.4, 0.17 | 0.672, the end | 36, 201 | 28.0 |

Beside the seeds: the control 0.5 h, the first check 0.2 h, `dp test` 0.2 h, the quiet before each night's first training 0.5 h. **Up to four nights of 8 h, as the scatter asks;** [Replaced in this copy: waiting for a free computer] is not in it, and the hours of the plan count, not the nights. By the simulation the seeds take 21 to 21.2 h in the mean at the measured scatters.

## 8. On the card

The driver, its looks at the card, STOP, HAP paused, and the entries of the display driver that break off a run are those of the replays (section 4 of their rule). Written out where it matters or differs:
- **Nothing is ended by force.** One training at a time. Detached job, no time limit.
- **A batch** is trainings of one program in one case, or up to 100 scores, about 4 minutes. Before it two looks 30 s apart must find the card free, and before a batch of DeePMD-kit [Replaced in this copy: the computer has been free for 15 minutes]. **Between two trainings** one look asks for STOP and [Replaced in this copy: other use of the computer, and before one of DeePMD-kit whether the computer was used in the last 15 minutes]; if so, the rest of the batch waits like a new one. After each training the driver's log is asked. [Replaced in this copy: If the computer is needed], what goes on is the training that runs, at most one of W by DeePMD-kit, 7.5 minutes, or a batch of scores. Scores count only when the driver's log has been asked after their batch.
- **A run that is broken off** is kept under another name and made again with the same seed. That is a run with an entry of the display driver between its start and 10 s after its end, or with a new one that the driver finds at its question right after the run (after a run that ended early for its numbers the question comes after the pause, and an entry of the pause does not count), or one that a restart of the machine, an end without numbers, a file that stayed locked or a full disk kept from being complete; a finite run whose model is no longer the one that was made, as a power cut may leave it, is such a run. If the driver's log gives no answer after a training, the job ends, but the run stays: before the plan and before the verdict the log is asked for the whole time of all runs, and without that answer there is neither. Any other run that has ended with its result, finite or not, is never repeated.
- **Nights and starts.** [Replaced in this copy: The job waits by itself while the computer is in use.] STOP ends it. **After STOP, once whoever set it has taken it away, and after one of these ends, if the driver has written no HOLD: a restart of the machine, a driver log that could not be read, a first end without numbers of a program, a container that outlived its client, Git, Docker or PowerShell without an answer, a file that stayed locked, a full disk, or a model that is no longer the one that was made, I write down the cause and start the job again, without a further word** (`run/starts.md`). Every other end goes to the lead. Before every such start but the one after STOP I ask the display driver's log for the time from the last start of the job to its end, or to the restart of the machine (the command is in the head of `run/own.py`; the time has to be in UTC and written just as there, `2027-01-01T05:00:00.000Z`: with a blank in place of the T, or without the seconds, it finds nothing and still says "0 entries"), and write the answer into `run/starts.md`. While the log gives no answer I do not start; I ask it again later. If it has an entry that is not of the harmless kind and for which no HOLD was written, I write HOLD. A restart of the machine is no end of the program, but for one case: a program that the driver has called LATE and that has written to no file for 60 minutes hangs. It is ended by a restart as soon as the user allows it, and that counts as its end without numbers (`run/own.py hang`). No number changes by a break and no score is opened. If a run of the first part is found broken off after the plan was made, it is made again and the plan stays. If the card is not free, it may take more nights than the hours fill; the lead is told.
- **A new entry of the display driver, a device fault, or a second end without numbers of the same program** ends the job, wherever it is found, and it is started again only on the lead's word (the file HOLD). A second entry in runs of the same program, a device fault, or a second end without numbers counts as a fault of that program, unless a cause outside it is shown.
- **Faults.** From the first judged run on, no file of the checkout, the driver or the judging changes under this rule, but for what follows. Every amendment is the lead's.
  - A fault of the **driver or the tester** alone that changes no result, such as a wrong path, is mended by a dated amendment and the runs go on.
  - A fault of the **tester** that changes a score is mended by a dated amendment, and all models of both programs are scored again by the mended tester; no training is lost and numbers of seeds that are already fixed stay. For this `run/work/closed`, `run/work/dp-test` and any `run/HOLD-OVER-*.md` are set aside as a whole, unopened: the job, first and then rest, scores every model again, keeps the runs that ended for their numbers as their result, and makes `dp test` again. If a verdict had been given, both are said, and the one judged again is the verdict of this rule. If the faulty scores had ended the rule after the first part, what the next point says of the count and the plan holds here too. A fault of the **driver** that changed what a run was made of goes to the lead by the last point of this section.
  - A fault of the **judging scripts** (`verdict.py`, `run/scatter.py`, `run/judge.py`), that is, one that does not do what a sentence of this text says, is mended by a dated amendment that names the sentence and the line, and the same scores are judged again. No run is lost, the text does not change, and numbers of seeds that are already fixed stay. If a verdict had been given, both are said, and the one judged again is the verdict of this rule. If such a fault had ended the rule after the first part, the count and the plan are made again (`plan.json` is set aside for it). If they end it too, it has ended as section 4 says of the new count and plan. If they let it go on, it goes on only if no score has been opened since; if one has, it stays ended without a verdict, also if "worse" had been said. The fault is said in the first sentence. If such a fault, or a fault of the tester that changes a score, is found after a plan that goes on and before a verdict has been given, the count is made again before anything else goes on, also where the point above says "first and then rest": `plan.json` and `plan.sha256.json` are set aside and only `first` is started. If the count of the runs that are not finite ends the rule, it ends as section 4 says. If it does not, the two files are put back in the place of the new ones, whatever the new scatters and the new plan say, and `rest` is started. After a verdict they stay in their place, and the verdict is judged again.
  - If a fault that may change a result is found in the training or the model of **omniMD or DeePMD-kit,** the runs stop after the program that is running. The lead decides whether it changes a result, from the source or from a repeat outside this rule, before any score is opened; in doubt it does. If it does, the rule ends without a verdict: all scores made so far are opened and published as "not judged", and the next rule, with new seeds, names this one, its scores and the fault in its first paragraph.
  - **A verdict that has been given stands** when such a fault is found later, with the fault said beside it. That a training of omniMD comes out worse or not finite is no fault; it is what the rule is there to find. (In the first part it ends the rule by section 4, with "worse" or without a verdict by their number, which is said first.) Only a fault found by other means, in the source or in a test, ends it.
- **Where this rule says nothing or two things** for something that happens, the runs stop after the program that is running and the lead decides in a dated amendment, before any score is opened. No amendment changes a case, a seed, a number of seeds, a level, a margin or a verdict, but for a verdict that is judged again after a fault of the judging scripts or the tester. The new hashes of an amendment stand in it (`AMENDMENT-*.md`, beside `RULE.md`), and the driver takes them from there.

**The driver** (`run/own.py`) is a copy in kind of the replays', on the same machinery (`../p4-dpa1-20261227/card/common.py`), from `omniMD-w12` at `ff39ef0`, with trainer and tester built once into `run/bin`. Before it starts it compares every hash of section 10. `run/test_own.py` takes it from the first step to the verdict with stand-ins for all programs; `run/plant_own.py` plants mistakes in it, in `scatter.py` and in `judge.py`: 166 mistakes, not seen: none. `run/dry-first.txt` and `run/dry-rest.txt` show every step with its first command and how many more of the kind there are, with `--stat-all-frames` in those of DeePMD-kit's trainings, from which its statistics over all frames come; `test_own.py` looks for it in every one.

## 9. What it will not show

- **No training from an own start with a virial term, and none with a neighbor list that is cut, was compared.** For those there are the replays from DeePMD-kit's start (case C) and the first check of the start.
- Attention layers; float32; batches of several frames; other lengths, cutoffs, slots or networks; `concat_output_tebd` off and a type embedding with a residual; for H systems it was not trained on.
- Whether the models are good (H's 20,000 steps are a fifteenth of HAP's training), how they behave in MD, which of the three (networks, statistics, order) a difference would come from, and no speed.
- How the models do in water that is not of the simulation they were trained on (section 2).
- "As good" does not mean equal: up to the margin worse is within it.

## 10. Files

The driver starts only with these files, and with trainer and tester as `run/bin/BUILD.json` names them. The start models and the scripts of the first check are those of `run/starts.sha256` and `run/check.sha256`, which it compares as well. The frames are those of `SHA256SUMS` of the replays' inputs, which it compares too.

| File | sha256 |
| --- | --- |
| `verdict.py` | 6013e397fdcd815fa20cd93411c84dbef267c4f7e93cbf4370acdf6f380b88cb |
| `test_verdict.py` | 913a327a66acb2207aa8a2dd12978d50d12a7ffe6a05d65003fa7daa83f7d5dd |
| `plant_verdict.py` | a2ae589cf389430e527aefab94e264dd4d88e7bbd0578a776fa2c778d6f20059 |
| `plant_verdict.txt` | d7f31af8e08bc4a46c7a15dc4971e67274478a77667ce9eda3102d8293bbd791 |
| `simulate.py` | 84e68ec66712d73929fe2b01061a23051a76bcc6bd718aebef62f9241c388691 |
| `simulate.json` | 49f1d45c180954d0221147e0e6da791595b9b8574e25bc5db7d1d2d70f4996ac |
| `again.py` | cbc537e1a72c3a377a5edf5c5e06d22311b5b5bd6993cecd11cd75e794a7806f |
| `again.txt` | c227f7c4c01331bf387d94db9d79efada60832ecb1d69def82689fe66a824174 |
| `calibrate.py` | 048cbf1c830c0e56c3aea76deb4291b86955b2454fbb15f617bf08f5c2ef1024 |
| `streams.py` | d49fef2e9c0dafe1c587391c4889c468b4f1dfb0e1cdd57adab80465b0eafca7 |
| `streams.txt` | f8e27a35aa5b1fc5fd7713f6747212330da5e67d529a357493dffbf8dcf2eb1e |
| `loader.py` | 0f380ace77bc31d6e3b5f2c4cb6ef1a5dc198d7e6f6a3852bd712d1e86f55924 |
| `loader.txt` | 95e29b990c55f6d92429b8fb3228fcd7075d257e5acfb29125dc087d982ba085 |
| `fill.py` | f32fedb43e412b6c04c0c03f01b730d9ebca1909e1031c6a340cc992488f2f2c |
| `scatter-H/dpa.py` | 12927efbf5702728a4fa50e8c0aa231419c728ba4d2576bfe6bc8aa79dc578ff |
| `scatter-H/train.py` | 4fa6b41d426a532ead3978d9406b9898dafc2896aa769340e57e121e8304a451 |
| `scatter-H/order.py` | 340dd7ca569be4e470c1e209b3cf92464a434841acf203f98c4659b591f98bb8 |
| `scatter-H/run.py` | e110e1a4a4927963353af78eaf503d6f7213838bfe1334c305aad959690ae172 |
| `scatter-H/scatter.py` | acd0b7c0bcf27dba25717548a8909b91b0a9ce92bdc5e7a63232da5e8f086ad5 |
| `scatter-H/scatter.json` | b68a1a822496aee1ce23ba987afe1a7a66d8f221d1856d7390b6390d5bd49db5 |
| `scatter-H/scatter.txt` | f0a8f617838f20f0ac3e3f5c2737f93fd0d4030eb3af344b9176cbc3165f4577 |
| `scatter-H/job.txt` | 9d12c98490ed2f879c48422bf8f7623ae10ccdbdac1d002eefe1c93a4f40b0d8 |
| `scatter-W/dpa.py` | f67c367f857d73698e3918fa2b01979be707fef06ddf08386cb127a4133902de |
| `scatter-W/train.py` | 4fa6b41d426a532ead3978d9406b9898dafc2896aa769340e57e121e8304a451 |
| `scatter-W/order.py` | ed14c038f85d47b9ff5d86f5643eb8b116eed56d42d947f661f7993d13d3d988 |
| `scatter-W/run.py` | c3e6721d899c934836bdb0a185dcd6f93b81aa2b7e279bbc23ed102c7dea871a |
| `scatter-W/check.py` | 5ed196008da48f5e66913b6f574676987a3a6f7cd23bdf6b36b45ac83f0933d1 |
| `scatter-W/scatter.py` | 2a18217612b1687232e42aae32d0dd1da2dc884ea723f6fcc847b7aa24b5606d |
| `scatter-W/check.first.py` | f10dd555b1d96f9318723a7cb1eb88d2fac39705b52325e151f569b71c9420a5 |
| `scatter-W/check-W.first.json` | f1fdcb33de116ea604a822f5c8c2e4de0c0bdbab520f019f858726d880561853 |
| `scatter-W/check-W.json` | 06d85f006758c505184074f9c72978e809d3b3637e82468141d953a9bd3c1c20 |
| `scatter-W/check-W-steps.json` | d4d6e5e2b79bd051e64938d2f5c6e0871f8d507f34f0e17b0fe3ed629e824b89 |
| `scatter-W/scatter.json` | 10aa7fb656e7fd786ca1d5bbd08dc25d7603e1d2ee87ecc8cc5d12e2c62dcec8 |
| `scatter-W/scatter.txt` | f4478b3e8ea2f3159c8b3496377b06acd46035ffcf4679e1cb8923c42193f433 |
| `frames-w/near.py` | c7fe73486d34a9a0ad3e2fd4288ca5057594e6bfc4d66a7e33813dac48e383f7 |
| `frames-w/near.txt` | f6752332506b94c9326c774c3bd25727c7bd90f77692a5448406c65da7f47937 |
| `lead-review-20261231/decision.md` | 22175f9bad93a85dec40de4503e5ebf4831be00325d1a1df63764e555caae4e9 |
| `lead-review-20261231/answers-2.md` | 6416515076c01f853c5968aa0311710af6ea1f876a3d4490597ef997591ba606 |
| `lead-review-20261231/delivery-3/level.md` | 609757437c419c4c6cfdd4a07e51d00eaa33f5293999787cbf7f9400871748bb |
| `lead-review-20261231/delivery-3/word.md` | 4f91999468204e6273a1ce3ff743efff791aa9cbb7b3d1b466d9679711019fa0 |
| `lead-review-20261231/mended-3/mends-last.md` | 979f208ae218e328c811cba04fd92ffc53d6c7faca8bb6e441c21aca4ac68acc |
| `lead-review-20261231/mended-3/point-4.md` | bcd96e1e94ab36449b99c676126be4078eae6c75d1c57201c8469506d75482d4 |
| `host/fresh/src/main.rs` | 394d9c3640517dd13bc025dda3016b42206cafc8237f94df8c229e8bcba2e973 |
| `host/dp_fresh.py` | 629b1d36cb6c5a76cdb330585f1a70a2121486b53c10228f8e69e531c337727f |
| `host/compare.py` | 195be8844864eb25aeb3c8a50cd08a85b2472ed46cb307ec754c3c7696c44bf3 |
| `host/compare.json` | ce564ec35c752d94f7c0b8820dbed5da46caaebe6e3c8eca00c4da872a94f4c0 |
| `host/commands.sh` | 69ab2abfb887ee27a8fd8848ac6546c28924f117425ae48cccbb58d431eb23e2 |
| `run/own.py` | 2e01dc76c43b5089dab22ededa8650e2a03d1f1840695178a301db49993f24bd |
| `run/first.py` | 57514a453f1991a9f275c4a8eeed9456fb051d071a2929322f1441d4e4eb6bcc |
| `run/rest.py` | 65d9a85e3e90ac35b943fc4aafe102e3030bbcaaaaf1428eda9a8e7b4090e102 |
| `run/made.py` | 0cfeeed663666581b53db608e55447610466b4776592b5edaeece4540ebc0bbc |
| `run/scatter.py` | 07a7bccdb736fd5e18bc64c75034f5ce6aaff5a665c11be2d5489a9ed77d1eaf |
| `run/judge.py` | 0f0a2d3cd637666467cdaa9cf88d06464e33ca69ebcca82f896e7821d0b22864 |
| `run/test_own.py` | b4eefd741bc41d050521a3aac9a34e5d883a0f211fd72a12d03c7e049795e4ab |
| `run/plant_own.py` | 2ef803b3a6a51aaf9c97b342325d76638c07a9ae0afb3ea656269f120df5eaa2 |
| `run/plant_own.txt` | 95477b3d825f5d2bde4ee2fcd8bad70c1644184b5ae3865e15672edd0bc451ba |
| `run/requests.sha256` | 94578bda0daeb9e01168f0e9a706a233c7264ae5cfb2a7e526b116ac5e86039f |
| `run/starts.sha256` | b3d2ce7ae4660932486880edcc41ffc0f0a6d749c482d675a005676429397284 |
| `run/check.sha256` | 0120ba3138fbc2e96a136b5f3cc6e67c891346b75dd894c5df04a70ed3a38698 |
| `run/bin/BUILD.json` | 5b0824aa4713f7d491bf48f2df224d79c7c655ef1ec97ac16a7cf85e6e6f9244 |
| `run/thirteen.txt` | 9f80550c7e235782565fb3dc01848a2b7d1a9e95de03abb17bef7ccd3a47e492 |
| `run/dry-first.txt` | 86dada663caad33333d7cd053c3766cc4d634cf4caade4c6f87fb079358c15d2 |
| `run/dry-rest.txt` | 7ce061693721adf13763893bf0390ffd13dc82d65cce2412b1c179622b510e7f |
| `run/job.sh.txt` | 011c96524ccf37ce75160ded399ff9789cb66718178ee9963f3dbbdbec4d63eb |
| `run/nan-check/program.log` | f0a9520e1369bdc5d7e4e2fa230b853659103899793ec364841dde09db9528a7 |
| `../p4-dpa1-20261227/card/common.py` | d7973ca7c40b7d60c5b86158743f8705834409faee49c65eb6286d84c7bca823 |
| `../p4-dpa1-20261227/replay/prepare.py` | 9df0134fd82f7039fbfb8b46bccf044bde97c8e8067a689d5385181962fc06ce |
| `readers.md` | f0b425e015b8ca28c1e7f93653d6cb7a5cbbdaee368d3f18e9bf836e20bde35a |
| `readers-second.md` | 4aa58c972fbaeb9303257e505b09ab4482041218320cf6b79ac222261520fca8 |
| `readers-last.md` | 84c2c28e3c4a6ce795db5ad088f29f99ff2d707671b990ea92c0dd79846e7f32 |
