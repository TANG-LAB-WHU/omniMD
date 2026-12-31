# Throughput benchmark: omniMD vs DeePMD-kit

Same model, same frames, same GPU. This is the baseline of the plan of
2026-10-29, whose milestone M2 compares against it (its state: [PLAN](../PLAN.md)).

## Case

- Model: official water `se_e2_a` example architecture (rcut 6.0 Å, sel [46, 92],
  embedding [25, 50, 100], axis_neuron 16, fitting [240, 240, 240]) with untrained,
  seeded weights. Throughput does not depend on weight values; every engine loads
  the same parameters (`.dp` → `.pth` for DeePMD, `.dp` → native JSON for omniMD).
  Built in float64 and float32.
- Frames: 64-molecule water boxes at 0.997 g/cm³, random orientations, replicated
  to 192, 1,536, 12,288 and 98,304 atoms.

## Run

```bash
# 1. Model and frames (DeepMD-kit 3.1.3 image)
docker run --rm -v $PWD/mlmd/bench:/work -w /work ghcr.io/deepmodeling/deepmd-kit:3.1.3_cuda129 python make_water_case.py cases
# 2. Native model for omniMD
docker run --rm -v $PWD/mlmd:/m -w /m ghcr.io/deepmodeling/deepmd-kit:3.1.3_cuda129 python native/tools/convert_deepmd.py bench/cases/water-se_e2_a-float64.dp bench/cases/water-se_e2_a-float64.native.json --units EvAngstrom --geometry dpmodel
# 3. DeepMD timings: Python DeepPot (GPU and 8-thread CPU) and LAMMPS pair_style deepmd (GPU)
docker run --rm --gpus all -v $PWD/mlmd/bench:/work -w /work ghcr.io/deepmodeling/deepmd-kit:3.1.3_cuda129 python bench_deepmd.py cases results/deepmd-<tag>.csv
# 4. omniMD timings (host; release build with --features cuda)
python mlmd/bench/bench_omnimd.py mlmd/bench/cases <target>/release mlmd/bench/results/omnimd-<tag>.csv
# 5. DeePMD reference E/F/V (CPU float64; DeepPot needs too much memory past 1,536 atoms)
docker run --rm -v $PWD/mlmd/bench:/work -w /work ghcr.io/deepmodeling/deepmd-kit:3.1.3_cuda129 python deepmd_reference.py cases water-se_e2_a-float64.pth 192 1536 > mlmd/bench/cases/deepmd-ref-float64.jsonl
# 6. omniMD GPU se_e2_a (host; cargo build --release -p omnimd-native --features gpu --bins)
python mlmd/bench/bench_omnimd_gpu.py mlmd/bench/cases <target>/release mlmd/bench/results/omnimd-gpu-<tag>.csv --reference mlmd/bench/cases/deepmd-ref-float64.jsonl
```

Step 6 also writes `omnimd-gpu-<tag>.json` with per-stage times and the energy,
force and virial errors against the DeePMD reference and against omniMD float64.
It times the exact embedding networks and the compressed mode (`--compress 0.5`).

The same six steps time the radial descriptor: `make_water_case.py cases/se-r
--descriptor se_e2_r` builds an se_e2_r model of the same sizes and the same
boxes, and every later step takes `cases/se-r` and `water-se_e2_r-float64`
where it has `cases` and `water-se_e2_a-float64` (step 4 does not apply: the
CUDA subset has se_e2_a only). `--descriptor se_e3` with `cases/se-e3` and
`water-se_e3-float64` does the same for the three-body descriptor, with the
embedding sizes DeePMD-kit's input has by default for it ([10, 20, 40]);
DeePMD's reference for it is taken at 192 atoms only, and DeePMD-kit 3.1.3's
compressed model of it was not usable as a baseline (it does not reproduce
the uncompressed model: see the summary), so DeePMD-kit is timed with its
nets only there. omniMD has tables for se_e3 since 2026-11-18.

`--descriptor hybrid` with `cases/hybrid` and `water-hybrid-float64` times a
hybrid of two descriptors, angular near the atom and radial further out: an
se_e2_a descriptor with a cutoff of 4.0 Å and `sel` [16, 32] and an se_e2_r
descriptor with the cutoff and `sel` of the other models, both with the
embedding sizes [25, 50, 100]. `--descriptor hybrid_e3` with
`cases/hybrid_e3` and `water-hybrid_e3-float64` times the se_e2_a descriptor
of the first model together with an se_e3 descriptor of cutoff 4.0 Å, `sel`
[16, 32] and embedding sizes [10, 20, 40] (DeePMD-kit with its nets only,
as for se_e3). The
sizes of these two models are this recipe's own choice, not an example of
DeePMD-kit's; the script stops if a descriptor has fewer slots than an atom
of the box has neighbors within its cutoff.

For a compressed DeePMD baseline, run `compress_deepmd.py cases` in the image
(the `dp --pt compress` steps with the minimum neighbor distance set to 0.5 Å,
because the untrained models do not store one), then step 3 with
`--skip-deeppot --compressed`. Before it is timed, compare the compressed
model with the uncompressed one on a frame (`deepmd.infer.DeepPot` on both):
DeePMD-kit 3.1.3's tables for se_e2_a and se_e2_r reproduce the nets, alone
and in a hybrid, its tables for se_e3 do not (see the summary). omniMD's
own tables for se_e3 are held against its exact nets, which equal
DeePMD-kit's uncompressed model.

The models are untrained and have no repulsion, so the LAMMPS run of step 3
is dynamics in which the atoms fall into each other sooner or later; its log
in `cases/.../lammps` shows the temperature. `bench_deepmd.py --held` takes a
time step of 1e-6 fs, so that every step evaluates the frame of the case
(LAMMPS then never rebuilds its neighbor list), `--max-atoms N` leaves the
larger cases out, and a run without a result after `--timeout` seconds (600)
is stopped and recorded: a run that needs more memory than the card has is
not refused on Windows, it takes minutes a step. The hybrid tables of the
summary use the held times; the tables of the other descriptors have the
NVE times, which a held run of 2026-11-16 confirmed. The top-level README
has held times since 2026-11-22, and since 2026-12-30 those of
`timings_in_turn.py` below.

## Both engines in one session

`bench_alternated.py` times omniMD and DeePMD-kit in one session,
alternated; the tables of the top-level README came from it until
2026-12-30:

```bash
# Host: the cases of steps 1, 2 and 5 in cases, cases/se-e3, cases/hybrid and cases/hybrid_e3, the compressed
# DeePMD-kit models, the image, and a release build of omnimd-native-gpu-eval; it times what steps 3 and 6 time, in turns
python mlmd/bench/bench_alternated.py <target>/release mlmd/bench/results/<name>.json --busy-check <command> --work <raw outputs>
python mlmd/bench/alternated_report.py mlmd/bench/results/<name>.json
```

A round has three slots, omniMD, DeePMD-kit and omniMD again, in reverse
order every other round; omniMD's repeat is the control, what the machine
adds between two runs of the same thing. An omniMD sample is one process of
`omnimd-native-gpu-eval --bench K`, K chosen so that the K evaluations take
about two seconds; a DeePMD-kit sample is one held LAMMPS run in the image
(`bench_deepmd.py --skip-deeppot --held`, which `--precisions`,
`--min-atoms` and `--max-atoms` narrow to the cases a slot needs). Of each
case the least sample is kept and the median recorded beside it. Before
every slot the driver waits until no container runs and the command of
`--busy-check` prints nothing (it should list the other users of the card;
on Windows a container's GPU work does not show as a process of its own),
checks the card again after the slot, and keeps the slot's clocks, memory,
temperature and load from `nvidia-smi`. It copies every LAMMPS log and
records what it says (steps, neighbor-list builds, cutoff, temperature, out
of memory), runs the evaluator from a copy whose hash it records, runs the
image by its ID (it never pulls), checks, untimed, the agreement of every
model with DeePMD-kit's CPU float64 result, and by default ends with
DeePMD-kit's single runs (`once`: 98,304 atoms, se_e3 in float64 at
1,536). Start it through an affinity
wrapper to hold omniMD's host side to chosen cores; Docker's virtual
machine is not held by that. `alternated_report.py` prints the se_e2_a
table that the README had until then, the controls and spreads of every case, the single
DeePMD-kit runs and the agreement.

`timings_in_turn.py` is the driver of the comparison that the README has now,
that of 2026-12-30 ([summary](results/SUMMARY.md#omnimd-and-deepmd-kit-timed-in-turn-2026-12-30);
Windows only). It times a new build of omniMD, an older one and DeePMD-kit in turn, on the water
cases and in the dynamics of a trained HAP model (`--hap-pb`: DeePMD-kit's
frozen TensorFlow graph of it, with the protocol and threads of
`hap_lammps.py`), by a rule that is frozen by its hash before the first run
that shows a time (some coarse bounds had been seen before that one all the same;
the summary tells which). In the dynamics DeePMD-kit has two rows, with a neighbor skin of 0, as
in `hap_lammps.py`, and with LAMMPS' default of 2 Å; the ratio for a size is
that of the row that is faster by the least to omniMD's float64 nets.
DeePMD-kit can compress such a graph; that is neither timed nor checked, so the
dynamics compare nets with nets and are not DeePMD-kit's fastest possible
setting, and omniMD's rows with tables or in float32 get no ratio. The text of
the driver says how it is called:

```bash
# Host: ten minutes of the idle desktop (for the limits of a start), hashes of all files, what the watcher costs, a small
# round without times, the session, its report
python mlmd/bench/timings_in_turn.py idle <readings>.json <files> --work <new directory>
python mlmd/bench/timings_in_turn.py manifest <manifest>.json <files> --work <new directory>
python mlmd/bench/timings_in_turn.py trial <record>.json <files> --manifest <manifest>.json --work <new directory>
python mlmd/bench/timings_in_turn.py dry <record>.json <files> --manifest <manifest>.json --work <new directory>
python mlmd/bench/timings_in_turn.py run <record>.json <files> --manifest <manifest>.json --work <new directory>
python mlmd/bench/timings_report.py <record>.json
```

Keep the readings, the manifest, all records and the work directories outside
the checkout given with `--new-repo`: a new file in it is a change, and the
driver refuses a new build whose checkout has changes, and names them. Copy
the records and `starts.txt` into `results/` after the last session.

It starts and goes on only while nobody uses the machine (`quiet_machine.py`
looks every 5 s for keys, other programs on the card or the processor, and a
lost driver), throws samples away for the reasons of the rule only and keeps
them in the record with the reason. If the card's counters or Docker give no
answer, the next one settles what ran meanwhile; after 60 s without, the card
pauses the session and Docker ends it. It ends no program by force: one that
hangs is reported and left alone. A file `STOP` in the work directory ends it
and holds the reason. The record shows no times until the session has ended,
and none at all if a run ended before its first sample; the work directory has
them, so nobody opens it before. Each of the three
blocks counts or does not count by itself (the dynamics only if every size has
its ratio), and `run --again <first record>` runs once more all that do not.
Every start is listed in `starts.txt` beside the manifest, and whether it got as
far as samples; once a `run` did, only one `--again` is let through, and no
third session. If the driver of a session was gone without an end (a reboot,
the power), `--again` and the report take the `session.json` of its work
directory, and the samples of rounds that were not complete do not count. They
refuse it while the process of that driver lives, which may only be waiting.
The manifest names the commit of the new build and how the watcher looks. The
trial says when that must change (`--between`, if the watcher costs more than 1%
and more than twice the error of that cost) and when it decides nothing (then once more with `--pairs 20`). A dry run says whether it had a
pause: the limit for other programs on the card comes from a valid one without.

## A real ensemble: the HAP pipeline models

`hap_*.py` repeat the comparison on a trained DeePMD se_e2_a ensemble and its
DeePMD npy test systems (written for the HAP pipeline tree, which is only read):

```bash
# DeePMD image: convert the models, write frames, DeePMD reference E/F/V
docker run --rm -v $PWD/mlmd:/m -v <pipeline>:/hap:ro -w /m <image> python bench/hap_prepare.py /hap/iter-004/train /hap/sealed-test/data/train bench/cases/hap
# Host: agreement of every model and mode with DeePMD, and with recorded test errors
python mlmd/bench/hap_check.py mlmd/bench/cases/hap <target>/release report.json --recorded <pipeline>/iter-004/train/sealed_test.json
# Host: batches of frames and all models as one committee; timings, and the committee against DeePMD
python mlmd/bench/hap_batch.py mlmd/bench/cases/hap <target>/release mlmd/bench/results/hap-batch-<tag>.csv --check report.json
# Host: model deviation through omnimd-mlmd timed per frame, optionally against another build
python mlmd/bench/hap_deviation.py mlmd/bench/cases/hap <target>/release mlmd/bench/results/hap-deviation-<tag>.json [--other <other target>/release]
# Host: replicas of a system advanced together (run-replicas) against the plain run
python mlmd/bench/hap_replicas.py mlmd/bench/cases/hap <target>/release mlmd/bench/results/hap-replicas-<tag>.csv <system> ... [--other <other target>/release]
# Host: 4-model deviation check and NVT timing through omnimd-mlmd (--features native-gpu)
python mlmd/bench/hap_md.py mlmd/bench/cases/hap <target>/release mlmd/bench/results/hap-omnimd-<tag>.csv <system> ...
# DeePMD image: LAMMPS with the pipeline's exploration protocol
docker run --rm --gpus all -v $PWD/mlmd:/m -v <pipeline>/iter-004/explore:<path the models were written for>:ro -w /m <image> python bench/hap_lammps.py <that path> bench/cases/hap bench/results/hap-lammps-<tag>.csv <run> ...
# Host: constant pressure through omnimd-mlmd against a finished LAMMPS fix npt run of the pipeline
python mlmd/bench/hap_npt.py <pipeline>/iter-004/explore/<run>_npt mlmd/bench/cases/hap <target>/release mlmd/bench/results/hap-npt-omnimd-<tag>.json --mode float64
# DeePMD image, then host: write the training systems as a dataset (no models), train from scratch, score on the test frames
docker run --rm -v $PWD/mlmd:/m -v <pipeline>:/hap:ro -w /m <image> python bench/hap_prepare.py /hap/iter-000/train /hap/<training systems> bench/cases/hap-train --models
omnimd-native-gpu-train request.json
omnimd-native-gpu-test trained.native.json mlmd/bench/cases/hap/dataset.jsonl > report.json
# Host: score an ensemble trained that way against the pipeline's recorded test errors
python mlmd/bench/hap_train_score.py mlmd/bench/cases/hap/dataset.jsonl <pipeline>/iter-000/train/sealed_test.json <target>/release mlmd/bench/results/hap-train-ensemble-<tag>.json model-0.native.json model-1.native.json ...
# DeePMD image: train DeePMD-kit on the same request and frames (the dataset written back as npy systems), convert its model for the same test command
docker run --rm -v $PWD/mlmd:/m -w /m <image> python bench/dataset_to_deepmd.py bench/cases/hap-train/dataset.jsonl bench/cases/hap-train/systems
docker run --rm --gpus all -v $PWD/mlmd:/m -w /m <image> python bench/deepmd_train.py request.json bench/cases/hap-train/systems <new output directory>
# Host: groups of models scored side by side by the one test command (omniMD's seeds, DeePMD-kit's converted models, ...)
python mlmd/bench/score_groups.py mlmd/bench/cases/hap/dataset.jsonl <target>/release mlmd/bench/results/<name>.json omniMD=a.native.json,b.native.json DeePMD-kit=<output directory>/model.native.json
# Host: DeePMD-kit's own methane and water examples trained by both programs, several seeds (WORK a new directory outside the repository; the script's text has every step)
python mlmd/bench/m1_parity.py prepare WORK --examples <deepmd-kit>/examples --tutorial <extracted quick-start archive>/DeePMD-kit_Tutorial
# DeePMD image, then host: replay that DeePMD-kit run in omniMD, frame for frame (the run with SAMPLER_RECORD=1, and its initial model from one step at a learning rate of 1e-30)
docker run --rm --gpus all -e SAMPLER_RECORD=1 -v $PWD/mlmd:/m -w /m <image> python bench/deepmd_train.py request.json bench/cases/hap-train/systems <run directory>
python mlmd/bench/deepmd_replay.py <run directory> mlmd/bench/cases/hap-train/dataset.jsonl <initial run directory>/model.native.json <target>/release <new output directory> --test mlmd/bench/cases/hap/dataset.jsonl
# Host: beside a replay, the same from a start changed by rounding-sized amounts, and the control in a wrong order (each a new output directory)
python mlmd/bench/deepmd_replay.py <the same arguments> --change-start 1e-14 --change-seed 1
python mlmd/bench/deepmd_replay.py <the same arguments> --wrong-order 1
# Before a replay: the gradient of step 1 of both programs, array by array (the initial run made with SAMPLER_RECORD=1; text below)
docker run --rm -v $PWD/mlmd:/m -w /m <image> python bench/step_one_gradient.py moments <initial run directory>/model.ckpt-1.pt <initial run directory>/moments.npz
python mlmd/bench/step_one_gradient.py request <initial run directory> mlmd/bench/cases/hap-train/dataset.jsonl <new directory>
omnimd-native-gpu-train <new directory>/request.json
python mlmd/bench/step_one_gradient.py compare <initial run directory>/moments.npz <new directory>
# Before a replay of a dpa1 model with fewer slots than neighbors: the frames in which the last slot is a tie
python mlmd/bench/neighbor_ties.py mlmd/bench/cases/hap-train/dataset.jsonl --rcut <rcut of the model> --sel <its sel>
# Host: repeat finished exploration runs of the pipeline with an ensemble of native models (manifest.json and model-K.native.json in a case directory)
python mlmd/bench/hap_explore.py <pipeline>/iter-000/explore <case directory> <target>/release mlmd/bench/results/hap-explore-<tag>.json <run> ...
# Host: an exploration of every system of the case at 300 and 500 K as one replica run, then its candidates (new output directory)
python mlmd/bench/hap_explore_all.py mlmd/bench/cases/hap <target>/release <output directory> --result mlmd/bench/results/hap-explore-all-<tag>.json [--npt-temperatures 300]
```

`hap_npt.py` reads the LAMMPS run's `conf.lmp`, `in.lmp`, `log.lammps` and
`traj.dump` and starts no LAMMPS itself; `hap_explore.py` reads `conf.lmp`,
`in.lmp` and `model_devi.out` of every run and compares the fractions of
frames below, inside and above the force-deviation window. The training request is the one in
[`native/GPU_TRAINING.md`](../native/GPU_TRAINING.md). `deepmd_train.py`
copies the request's `model`, `learning_rate` and `loss` sections and its
steps, batch size, seed and display interval into a DeePMD input script, runs
`dp --pt train` and `freeze`, and writes the trainer's own time per batch and
the model converted for omniMD; the request's `dataset` and `output` paths
are the host's and are not read there. The request may ask for a hybrid:
its `precision` then goes into every descriptor of the list. It may ask
for se_e3, alone or in a hybrid, as well. With `--stat-all-frames` DeePMD-kit
takes the statistics of the input and the energy bias from every frame, as
omniMD does, and not from its default of 10 batches a system: the script
counts the frames and writes `data_stat_nbatch` into the model section. A
request for `dpa1` (`se_atten`) must have `"attn_layer": 0` written out, because
DeePMD-kit's default is 2, and one integer as its `sel`; options that the
conversion would refuse after the training are refused before it.

`deepmd_replay.py` takes the random numbers out of a comparison of the two
trainers. DeePMD-kit writes the system and the frame of every step when it
runs with `SAMPLER_RECORD=1`; omniMD then starts from DeePMD-kit's initial
model and is given those frames in that order, batch by batch, with the run's schedule and
loss, and the script reports how far its parameters end from DeePMD-kit's
and the errors of both models on a test set with their ratios: energy, force
and, where frames have a label, virial. Of a `dpa1` model it compares the
type embedding, the embedding net and the fitting net; a model with a trained
part it does not know is refused before anything runs. A run can amplify
rounding, so a replay is read beside others from a start in which every trained
number is changed by a relative 1e-14 and 1e-12 (`--change-start`, with
`--change-seed` for the signs). `--wrong-order` takes the steps after the first
in a drawn order: a control, which must end elsewhere, and whose report shows only
the first of the displayed steps. A longer run than one
part (`--part`) goes in parts, each continued from the snapshot of the one before
(the trainer loads at most 10,000 frames, so 10,000 steps of one frame or 2,500 of four). Run it with nothing else on the
card: the trainer of a part is stopped by force once its snapshot is
written, and a DeePMD-kit training in Docker that was running beside one
such stop ended with a device error. With `--share-card` no trainer is
stopped: a part is a run of its own with the same learning rate at every step,
which asks for parts longer than `decay_steps`.

`step_one_gradient.py` is the check before a replay: from one model and on one
batch, Adam's first moment after one step is a tenth of the gradient in both
programs. The initial run (one step at 1e-30, made with `SAMPLER_RECORD=1`)
gives DeePMD-kit's, by the name of the parameter; omniMD gets a request of its
own, with the batch of that step and the prefactors of the loss rounded to
float32 as DeePMD-kit has them. Every array must agree to 1e-9 of its largest
entry, and none may be missing, left over, or zero in one program only: over all
numbers together, an error in a small array would not show. It knows `dpa1`
without attention layers and `se_e2_a`. `neighbor_ties.py` lists the frames in
which the last neighbor that has a slot is as far away as the first one that has
none: the two programs may keep different ones there. `--keep OUT.jsonl` writes the
other frames as a dataset.

The errors `deepmd_replay.py --test` reports are omniMD's evaluation of both
final models. DeePMD-kit's own come from `dp test`, which
[`check_export_deepmd.py errors`](../native/tools/check_export_deepmd.py) runs on
every system of the test set and holds to omniMD's numbers (1e-6 relative):

```bash
# In mlmd, so that the paths are the same in the image. DeePMD image: the test set as npy systems, and omniMD's final model as graph.pth (DeePMD-kit's has one in its run directory)
docker run --rm -v $PWD:/m -w /m <image> python bench/dataset_to_deepmd.py <test set>.jsonl <test systems>
docker run --rm -v $PWD:/m -w /m <image> bash -c 'python native/tools/export_deepmd.py <replay directory>/model.native.json <replay directory>/model.dp && dp convert-backend <replay directory>/model.dp <replay directory>/graph.pth'
# Host, then DeePMD image: once with <run directory> and once with <replay directory> as DIR
omnimd-native-gpu-test DIR/model.native.json <test set>.jsonl > DIR/test.json
docker run --rm -v $PWD:/m -w /m <image> bash -c 'python native/tools/check_export_deepmd.py errors DIR/graph.pth DIR/test.json DIR/dp-test.json <test systems>/*'
```

`dp-test.json` has for every system the frames and the energy, force and virial
errors, `dp test`'s first and omniMD's second.
Every system of the test set must be given, and a system must have a virial for
all of its frames or for none: `dataset_to_deepmd.py` writes none for a system
that has it for some, and omniMD scores those. For dpa1 `errors` has been run in the
[replays of 2026-12-31](results/SUMMARY.md#replays-of-deepmd-kits-dpa1-trainings-without-attention-layers-met-in-the-three-cases-of-the-rule-2026-12-31).

Run steps 3 and 4 one after the other, never at the same time, so they don't
compete for the GPU. `cases/` is generated and git-ignored. Step 3 accepts
`--skip-deeppot` or `--skip-lammps` to rerun one route into a separate CSV.

The Python DeepPot route runs out of GPU memory from 12,288 atoms on a 24 GB card,
and on the 2026-10-29 Windows run the Docker Desktop VM went down during the
float32 attempt at that size. Use the LAMMPS route for the large cases.

## Metrics

`ms_per_eval` is one energy/force/virial evaluation; `us_per_atom_step` divides it
by the atom count. A LAMMPS row's `ms_per_eval` is the loop time of its timed
run divided by the steps, the integrator included (`Pair` takes over 99% of
the loop in a held run), and its `ns_per_day` follows its time step (0.5 fs,
or next to nothing held).
`peak_mem_mb` is the PyTorch allocator peak (DeepPot GPU rows only). Failed cases
are kept as rows with `status` = `oom`, `rejected`, `timeout` or `error`.

`bench_omnimd.py` (step 4) subtracts the fastest one-frame run from the fastest
K-frame run (three repeats each), which removes start-up and model loading but
still includes per-frame JSON parsing; that favors DeepMD slightly at large
sizes. The GPU evaluator of step 6 and of `bench_alternated.py` times in its
own process instead (`--bench K`: the mean of K evaluations of one frame after
two untimed ones). Each of its evaluations bins the atoms on the host and
searches their neighbors on the device anew, runs the kernels and downloads
the energy, forces and virial, where a held LAMMPS run never rebuilds its
neighbor list.

## Results

See `results/` and the summary table in `results/SUMMARY.md`.
