# Replays of DeePMD-kit's dpa1 trainings (rule)

By the assistant, from section 5 of `../DESIGN-PR5-gpu-training.md`, which the lead accepted in substance on 2026-12-27. The lead accepted the draft of this rule on 2026-12-28 (sha256 dbef727c...). Since then only the title and these two paragraphs were brought up to date, and no script changed. It stands as `RULE.md` and is closed by its hash, which the lead's word names, before anything of it runs on the card. What the card has to tell goes into files of its own (section 9), not into this one.
**No dpa1 model has been trained by either program for this, and no whole dpa1 training has been run by omniMD at all.** Known before: DeePMD-kit's gradients of single small frames are reproduced by omniMD's CPU library, and since the card tests of PR 81 (2026-12-30, one RTX 4090) by its trainer: nine frames, the loss within 1e-12 of itself and every array of the gradient within 1e-9 of its largest entry, in float64. PR 78, 79 and 81 are merged. In those tests the trainer has also made steps of its own on small frames; none of them followed a training of DeePMD-kit.
Known from replays of other descriptors (M1): water ended within 1e-7 of DeePMD-kit's errors, `nopbc` within 2e-4, and one of four seeds of `ch4` 10 % off: that run amplified small differences until it forked, there the shift of its start by the old recipe (one step at a rate of 1e-12, now 1e-30) and DeePMD-kit's float32 prefactors. From the exact start it still ended 2.9 and 1.9 % away, because of the prefactors, **which differ here too** (section 6).

## 1. Question

Is one training step of omniMD's trainer for dpa1 without attention layers the same as DeePMD-kit's, over a whole training? omniMD starts from DeePMD-kit's own start model and takes its frames in its order.
It is no race of seeds and says nothing about fresh networks, about omniMD's statistics or its own order of frames, and **no time measured here is a result**.

## 2. Runs

| | W | H | C |
| --- | --- | --- | --- |
| Data | DeePMD-kit's water | HAP iteration 0 | the systems of H with a virial label |
| Frames trained / tested | 320 / 80 | 171 / 83 | 127 / 83, 65 of them with a virial |
| Types | 2 | 5 | 5 |
| Slots N (`sel`), all types together | 120 | 212 | 60 |
| Most neighbors within 6 Å, trained / tested | 108 / 104 | 98 / 99 | 13,618 of 14,154 atoms have more than 60 |
| Frames with a tie at the last slot (1e-9 Å) | - | - | none, trained or tested; so none is left out |
| Sides, bias of the type embedding | one, none | two, trained | two, trained |
| Virial in the loss | no (0, 0) | no (0, 0) | 0.02 at the start and the end |
| Steps, the longest | 40,000 | 20,000 | 5,000 |
| What it adds | a plain case | five types, both type inputs, the bias | the nearest N in training, the virial |

**Alike in all:** float64; cutoff 6 Å from 0.5; embedding 25, 50, 100, 16 axis neurons, type embedding of 8 numbers, `concat_output_tebd`; fitting 240, 240, 240 with timesteps; energy 0.02 to 1, force 1000 to 1; one frame a step;
learning rate 1e-3 to 3.51e-8 (W) or 3e-8 (H, C) in 50 stages, so `decay_steps` is the length over 50; statistics and energy bias over all training frames; no validation during the training, since that changes DeePMD-kit's order.
**Seeds:** k = 1 and 2 for both nets, 10 k for the training. The test frames are never trained on (the nearest pair of a trained and a tested frame is 0.18 Å rms apart for H in Cartesian coordinates (0.167 Å if compared in fractional ones), and 0.012 Å for W, where 23 of the 80 are nearer than 0.18 Å); 18 of the 83 of C are of the two systems without a virial, on which C never trains; no model is chosen by them and no number goes into HAP's records.

**For every case and seed:** DeePMD-kit's start model (its request with one step at a rate of 1e-30), its training with `SAMPLER_RECORD=1`, and three runs of omniMD in its order:
`same` from the start model as it is, `up14` and `up12` from it with every trained number changed by a relative 1e-14 and 1e-12. **For seed 1 of every case** also `wrong`: the steps after the first in another order, over the full length.
That is 6 starts, 6 trainings by DeePMD-kit and 21 by omniMD.

## 3. Before the judged runs (first part, `first.py`)

For every case with seed 9, never judged:
1. **The gradient of step 1** at the start model, array by array, each to 1e-9 of its largest entry, none missing or zero in one program only. For this alone omniMD gets the prefactors rounded to float32, as DeePMD-kit has them (else they differ by 2.2e-8).
   The same check is made for the starts of seeds 1 and 2 before any judged replay. If one fails, no replay starts.
2. **200 steps** by DeePMD-kit, replayed in the right order, which must end within 1 % of its errors, and in a wrong one, which is only looked at. This shows a fault of the tools; what happens then is said in section 9.
3. Both final models by `dp test` (section 5).

**The lengths** follow from the speeds of these runs by `lengths.py`, which refuses a first part that has not passed and lets no error into the lengths. A training by DeePMD-kit is expected to take its steps times the seconds a step of its log (without the first 20), and what the short run took besides;
a replay the same with the seconds a step of omniMD's trainer, and what the short run took besides for each part. For each case the longest of 40,000, 30,000, 20,000, 10,000 (W), 20,000, 15,000, 10,000, 5,000 (H), 5,000, 2,500 (C) is taken
whose training by DeePMD-kit is expected to end within 30 minutes. If the two trainings and seven replays of all three cases together are expected to take more than 6 h, W goes down one length, then H, then C, and so on in turn until they do not.
If nothing fits, the lead is asked.

## 4. On the card

- After P3's verdict and the merges of PR 78, 79 and 81; each part on the lead's written word. Before, between or after the starts of unit 8, never beside one: both hold the lane `gpu-omnimd`. If both are ready, unit 8 gets the quiet night.
- From `omniMD-w10`, a checkout of `shawn_dev` for the replays alone, clean and not moved until the main part is over, but for a repair before the first judged replay (section 9). One build for both parts: the first start keeps trainer and tester in `bin/` with commit and hashes, and the driver refuses any other afterwards, also if `shawn_dev` has gone on.
- Before every program the driver looks at the card as the card tests do: twice, 30 s apart, no game, no container of HAP or P3, less than 16 GB in use, no STOP. It starts only if HAP is paused and ends if the pause ends.
  Before a training by DeePMD-kit, which is the long and heavy one, there must also have been **no key and no mouse for 15 minutes**, looked at once more when the card is free; if somebody was seen on the card while the driver waited, another 15 minutes pass. The rest of unit 8's conditions (processor load, desktop) serve timings and are not asked for: other load changes no result here.
- **Nothing is ended by force.** If a game starts, the program that runs goes on to its end and no other starts. That is at most one training by DeePMD-kit, 30 minutes by the length above, or one replay of omniMD with all its parts, between which nobody looks, or `dp test` on two cores.
  A program that the driver has called LATE and that has written to no file for 60 minutes hangs. It is ended by a restart of the machine, as soon as the user allows it. For section 9 it then ended without numbers, and neither the hang nor the restart is a cause outside it.
  A replay that is expected to take longer than 30 minutes is told to the lead before the main part.
- A new entry of the display driver or a device fault ends the whole run (as in the card tests), and what ran then counts as broken off. The log is asked at the end of a program and 10 s later; without an answer the run counts as broken off too.
  An entry can come later still. So the last step asks the log for the whole time of the main part: a run is broken off if the time of an entry lies between its start on the card and 10 s after its end. The times alone decide, no ratio. (An entry with the text "FECS Exception: Logging error" is only recorded, as in the card tests: it also comes when a program of omniMD ends normally.) What was made of such a run (the replays of a training, the tests of a model) goes with it.
- A run broken off is kept under another name and made again. A run that is complete is never repeated, whatever came out, except with a broken one it was made of, and in a first part that is made again (section 9).
- Order: starts and gradients of all; then seed 1 of H, C and W, then seed 2, each with its replays. STOP is for the machine or the user, never for a ratio in the log.

## 5. What is measured

The final models only, never a snapshot: energy error per atom, force error, and for C the virial error per atom, all as root mean squares over the test frames by `omnimd-native-gpu-test`, for DeePMD-kit's model (converted) and omniMD's alike. **These numbers are judged.**
Beside them `dp test` gives DeePMD-kit's own errors of DeePMD-kit's model and of the model of `same` (exported), system by system. If the two tools differ by more than 1e-6 of a value, that is a result, and the case has no verdict until it is explained; the other cases go on. **The lead ends the hold, in a dated amendment that says the cause.** It names the evidence too, and is written only when no run of the main part is left to make and the last step has run after them. If no file that made the judged numbers was at fault, the verdict is that of section 6. Otherwise this rule ends (section 9). If several cases are held, one amendment ends all the holds, when every cause is known; if one of the causes is a file that made judged numbers, none of these cases gets a verdict. A difference of a `dp test` that is made again because a run was broken off stands in the result beside the new test, and is told to the lead.
The rows and the verdict of section 6 stand in `result.json` beside "no verdict" from the start.

## 6. Verdicts

For each case, seed and error, with *o* the error of `same` and *d* that of DeePMD-kit's model:
- **within the bar:** |o/d - 1| ≤ 0.01.
- **`wrong` is seen** in an error if it is not finite, or if it is beyond the bar **and** outside the spread of seed 1 in that error, measured as a miss is. Inside the spread it shows no more than a change of the 14th digit does. If `up14` or `up12` of seed 1 did not stay finite, `wrong` is not seen in any error.
- **spread:** the largest of `same`, `up14` and `up12` over the least of them, minus 1, for this error and seed alone. A miss is **inside** it if the larger of o and d over the other, minus 1, is not more than the spread.

| A case is | if |
| --- | --- |
| missed, unexplained | an error of a seed is beyond the bar and not inside the spread, or `same` did not stay finite and DeePMD-kit's training did |
| undecided | DeePMD-kit's training of a seed did not stay finite; nothing of omniMD is run for that seed |
| missed, not decidable by this replay | an error is beyond the bar, and all that are lie inside the spread |
| not met: the bar showed nothing | all are within the bar, but `wrong` is not seen in any error |
| **met** | all errors of both seeds are within the bar, and `wrong` is seen in one at least |

The first line that holds counts. **Not finite** means that omniMD's trainer stopped with a loss or weights that are no finite numbers, or that DeePMD-kit's trained model holds such numbers. That is a result and not repeated. `up14` or `up12` not finite: it is left out of the spread, so it excuses no miss, and is said.
A program that ends for any other reason stops the part; the lead is told, and what is made again is said in section 9.
A case has **no verdict** as long as one of its runs is missing, the gradient at one of its starts has not passed, or `dp test` differs (section 5).

All ratios and spreads are shown, also for a case that is met: a spread above 1 % there is said beside it, since the bar was then met partly by luck. Those of the complete runs of a case without a verdict are shown too, and every run that was broken off is named, with its ratios, "not finite", or that it has none.
A miss inside the spread for which d lies beyond all three runs of omniMD is said as well:
of four runs that differ by rounding alone, one given run is the least or the largest in half of the cases, so this decides nothing, but it is worth a look.
The other way round, a miss a little outside the spread can come from rounding alone too (in a fork with two ends, in about half of the misses). "Unexplained" says that this replay does not explain it, not that a fault was found.
Two changed starts are a small sample, and they do not cover the prefactors, which differ by up to 6e-8 between the programs all along (omniMD keeps float64, the user's decision of 2026-12-22): a miss that these explain is looked into afterwards, under an amendment, and stays a miss.
**The training of dpa1 is said to follow DeePMD-kit's** only if all three cases are met. Otherwise each case is said as it is; one does not speak for another. A judged run is not repeated because of its result, and no seed is added.

## 7. What it does not show, to be said with the result

Attention layers; fewer slots than neighbors at another N than 60; a type embedding with a residual (its length equal to the number of types or twice that), `concat_output_tebd` off, timesteps in the embedding net, frames without a cell, several frames a step, float32, a virial weight that changes during the training, systems with and without a virial in one training with the virial term: these have at most the tests on single frames.
omniMD's own fresh networks, statistics and order. Whether the trained models are good: 20,000 steps are a fifteenth of HAP's training.

## 8. Files

| What | sha256 |
| --- | --- |
| `inputs/SHA256SUMS`, over 211 files written by `prepare.py` (the same twice) | cc68674adff19dd7ff968c77989c77b770b3e335abbcbc190c16397c84c2b028 |
| `inputs/W/train.jsonl` | dadae0ba365b1cc54d52fe577e769b73bd963a1a70310a11db7bc85b6918b44b |
| `inputs/W/test.jsonl` | 71c47a47c3768ec7e69115d74c9af23a3d0dd50260afe28157401965e029e1c3 |
| `inputs/H/train.jsonl` | 03f9a2666eb5ffd6e8501ffbbd794ef5d6a2d374da36054cb457c258394e1644 |
| `inputs/H/test.jsonl` | fc96e51c6386b5a311637c3768aaa4e77cdb76c5ee280052691cd0b5544fbe8e |
| `inputs/C/train.jsonl` | d7aefe40ab274445068eae448543efa043e10882db8459f50eec340ddf999ee7 |
| `prepare.py` | 9df0134fd82f7039fbfb8b46bccf044bde97c8e8067a689d5385181962fc06ce |
| `replays.py`, the driver, with `first.py` and `main.py` | 8cf77539c052462e43f9d0d9f99f8c816458f4c62da1290c2d2b60bba058a068, 9272889b5f91a5f8e5ce7ecf2eed0b0f5abb9d804441f7ae73d1ab8e19920cb0, a68457a7501d9fa06dcf6f0ebfb28c76351aaf2f7468221eb5e939a8dbfba72a |
| `lengths.py`, `test_replays.py`, `plant.py` | c496b84e5f4fe1f5bca58c8b56dabc2fbe1545e63bfd56cc3fa65b4f5657b908, bf3df07e9f28d23cc37528b375bdaff84b8daad2d4e5e48932135516d8b1fbd1, 4cd82f6bbd4805177e5ea18db436572fef551b475a8a2d946d6f13a2ee5a9b9e |
| `../card/common.py`, not changed | d7973ca7c40b7d60c5b86158743f8705834409faee49c65eb6286d84c7bca823 |
| DeePMD-kit 3.1.3 (`3.1.3_cuda129`), image ID | 452bf3f7bb47b6f21f64f6b735b2a1500037b379d0620b3ef040b20bbf7ea319 |

The requests stand in full in `inputs/requests/`, one for every length. **Commands:** `python -B first.py dry` and `main.py dry` print every one of them and what is missing; the driver runs exactly those (`dry-first.txt`, `dry-main.txt`). The jobs are `job-first.sh.txt` and `job-main.sh.txt`. Verdicts, lengths and the way of the driver are tested by `test_replays.py`, 45 tests with stand-ins, which see all 114 mistakes of `plant.py` (`plant.txt`).
The tools are those of `shawn_dev`: `deepmd_train.py`, `deepmd_replay.py` (with `--share-card`, parts of 5,000 steps or half the run), `step_one_gradient.py`, `dataset_to_deepmd.py`, `check_export_deepmd.py`; at 35ed591 they are the same files as in PR 78, 79 and 81. The lengths are kept by `work/lengths.sha256` from the first start of the main part on.
**Tried on the CPU, 2026-12-28, after the verdicts had been written into the driver, before this text was finished** (`cpu-try/`, 2 cores, card hidden): for every case DeePMD-kit took the request, made the start model and three steps, wrote the record of its frames, and its trained model was converted to omniMD's file and back.
`deepmd_replay.py` accepted run, record, start and dataset of all three up to the start of the trainer, which was not there. Only exit codes, names and sizes were looked at, no error. omniMD's side has not run.

## 9. What only the card can tell

| | How it is set | Where it stands |
| --- | --- | --- |
| 1. the build | `shawn_dev` when the first part starts | `bin/BUILD.json`: commit, sha256 of trainer, tester and this rule |
| 2. DeePMD-kit's and omniMD's seconds a step | the first part, 200 steps of each case | `lengths.txt`, written by `lengths.py` |
| 3. the lengths, the longest run in minutes | section 3, by `lengths.py` | `lengths.json`, with the hash of its `BUILD.json`. The first start of the main part forms them again and refuses a difference; from then on the file stays, by its hash (`work/lengths.sha256`) |

**Order:** the lead reads this; it is closed as `RULE.md`; the lead's word with its hash; the first part; the lead reads its record and the three files; the lead's word with the hash of `lengths.json`; the main part. The driver does not start without `RULE.md`, nor with another one than at the first start, nor the main part without a first part that has passed.
If the main part has stopped for a fault, `main.py run --from judge` is run first, before anything is changed, set aside or decided: it asks the log of the display driver for the time of all runs so far, and what an entry broke is made again (section 4).

If a fault of the tools shows before the first judged replay, wherever that is, it is repaired and said, `work/` and `bin/` are kept under other names, and the first part is made again. No bar changes with it, the 1e-9 of the gradient included.

**From the first judged replay on no file of the checkout is changed under this rule.**
- **A fault of the machine** (disk, memory, Docker, the display driver) changes no file. The run it broke is made again, with what was made of it (section 4).
  - A device fault in omniMD's trainer or tester, or another end of one of them for anything else than its numbers, is a fault of the program unless a cause outside it is shown; the same one a second time always is. An entry of the display driver alone is no such cause, since an illegal access by the program leaves one too.
  - An entry in the time of a run that itself ended normally breaks it off by the times (section 4), without a decision. If that happens a second time to runs of omniMD's trainer or tester, it counts as a device fault.
  - A training by DeePMD-kit, a container or a Python tool that ended without a cause that can be shown is made again once; a device fault or an entry of the display driver is no such cause. The same a second time ends this rule.
  - "The same" is such an end of the same program (omniMD's trainer, its tester, a training by DeePMD-kit, `dp test`, or any one other tool), in whatever run and with whatever message. A power cut or a restart of the machine does not count, unless the restart ended a program that hung (section 4).
  - After a device fault, or an end without numbers of any program, the lead writes down which it was, and by what evidence. Only with that word is the main part started again; this goes before section 4.
- **A fault of a program ends this rule:** a file of the checkout would have to be changed, a gradient fails after the first judged replay, or `dp test` differs because of a file that made the judged numbers. The verdicts given stand, with the fault said beside them, and a case without one stays without one. The repaired programs are judged by a new rule, which makes everything
  again and names this one, its verdicts and its ratios in its first paragraph, a miss in its first sentence. It has the inputs (`SHA256SUMS`), cases, seeds, bar, table of verdicts and rule for the lengths of this one; only the build and the named repair differ. Anything else is a new design and is read as one.
  A fault that did not stop the main part ends the rule as soon as no run is left to make and the last step has run after them, not before, and a case still held then stays without a verdict. A fault that only makes `dp test` differ is settled by section 5 instead.
- **A script of this folder** is changed only if no command changes with it: because it stopped or could not go on, or because the judging or the result departs from the text of this rule. A dated amendment names the sentence and the line. All cases are then judged again from the same files, and the new verdict replaces the old one, which is said beside it. If a command would have to change,
  the rule ends as above.
- **Where sections 4 to 9 order nothing, or two things, for something that happens in the main part, this rule ends** in the same way.

Afterwards only dated amendments, in a file of their own; none changes a case, a seed, a length, a bar or a verdict that has been given. **A verdict is given** when the last step has written it without "no verdict", or when the lead's amendment that ends a hold (section 5) has said it. Only a corrected judging script, or an entry of the display driver in the time of its runs,
takes it back; both are said.

The record goes into `bench/results/` with a section in `SUMMARY.md`, by a PR.
