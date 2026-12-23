# 100 ps of NVE against DeePMD-kit in LAMMPS (2026-12-21 to 23)

Energy conservation of the GPU runtime and of DeePMD-kit in LAMMPS, on the same model, from the same start states. The
rule was written before the runs and amended twice: the order of the runs, and an error of the analysis script that
touched no energy. No criterion changed. The rule, the raw logs and the trajectories are kept outside the repository.

**By the rule, omniMD passes:** all eight of its runs conserve the energy far within the gate, and so do the four of
LAMMPS. Whether omniMD drifts less or more than DeePMD-kit is not settled by these runs (below).

## Setup

| Item | Value |
| --- | --- |
| Model | se_e2_a, model 0 of iteration 4 of the HAP pipeline, trained with DeePMD-kit; an intermediate model, not qualified for production |
| System | bulk hydroxyapatite, 88 atoms, 9.424 x 9.424 x 13.758 Å |
| Start states | two seeds: velocities at 300 K, 20 ps of NVT (CSVR, 100 fs) in omniMD; the end state, written with 17 digits, starts every run of that seed in both engines |
| NVE | velocity Verlet, 0.5 fs, 200,000 steps, energies every 20 steps |
| omniMD | the Linux release build of `eb1bde0` of [the Linux validation](LINUX_CUDA_VALIDATION.md); networks in float64 and float32, each exact and with tables (`compress_min_distance` 0.5) |
| LAMMPS | 29 Aug 2024 with DeePMD-kit 3.1.3, in the same container; the frozen TensorFlow model (uncompressed) and the compressed PyTorch model; neighbor skin 0; run in segments joined by binary restart files |

Gate, that of the HAP project's own validation: the least-squares slope of the total energy over the whole run is at
most 1.0 meV/atom/ps in size, for every run by itself, and the run completes its 200,000 steps.

## Drift

Slope and standard error in meV/atom/**ns**, from the means of 20 blocks of 5 ps. The gate is 1,000 in this unit.

| Engine | Seed 1 | Seed 2 | Gate |
| --- | ---: | ---: | --- |
| omniMD, float64 | +0.0043 ± 0.0035 | +0.0083 ± 0.0036 | pass, pass |
| omniMD, float32 | -0.0077 ± 0.0039 | +0.0010 ± 0.0038 | pass, pass |
| omniMD, float64, tables | -0.0089 ± 0.0039 | +0.0062 ± 0.0044 | pass, pass |
| omniMD, float32, tables | -0.0002 ± 0.0028 | +0.0168 ± 0.0028 | pass, pass |
| LAMMPS, TensorFlow | +0.0151 ± 0.0054 | -0.0023 ± 0.0031 | pass, pass |
| LAMMPS, PyTorch, compressed | +0.0092 ± 0.0043 | -0.0019 ± 0.0048 | pass, pass |

- The largest slope of omniMD, 0.0168, is about 1/60,000 of the gate; the largest of LAMMPS is 0.0151.
- Five of the twelve slopes exceed two standard errors, in both engines and with both signs. The errors are probably
  too small: in 11 of the 12 runs they grow with the length of the blocks, so the energy also wanders more slowly than a block.
- "No worse than DeePMD-kit", the wording of the plan of 2026-10-29, is therefore **not shown for every run**. With
  float32 and tables, seed 2, the slope is larger than those of the two LAMMPS runs of that seed by 0.0145 ± 0.0042 and
  0.0149 ± 0.0056; for seed 1 it is smaller than both. No other omniMD run differs from a LAMMPS run of its seed by two standard
  errors. Two seeds do not tell a small drift of float32 tables from chance.
- The total energy fluctuates by 0.006 to 0.008 meV/atom (standard deviation) in all runs; its largest
  excursion from the first sample is 0.021 to 0.031 meV/atom. At the joins of the LAMMPS segments it steps by at most 1.5e-11 eV.
- Mean temperatures of the runs of a seed lie within 0.13 K (seed 1) and 0.09 K (seed 2) of each other, with standard errors of 0.04 to 0.06 K.
- The centre of mass stays below 1e-13 Å/ps. No frame, taken every ps, fails the geometry check of the HAP project, and omniMD
  counted no neighbors beyond `sel`.

## The start of the trajectories

Separate runs of 3 ps with every step written; largest value of the two seeds:

| Pair | Force, step 0 (eV/Å) | RMS separation up to 500 fs (Å) | Rule |
| --- | ---: | ---: | --- |
| omniMD float64, LAMMPS TensorFlow | 1.7e-13 | 3.0e-07 | at most 1e-9 and 1e-3: pass |
| omniMD float64 with tables, LAMMPS PyTorch compressed | 2.9e-07 | 3.8e-07 | at most 2e-5 and 1e-3: pass |
| the first pair, omniMD's masses scaled for LAMMPS's unit constant | 1.7e-13 | 3.2e-13 | reported |
| omniMD float64, the same run again | 3.7e-15 | 1.5e-14 | reported |

The two programs convert eV to their mass unit with constants that differ by 1.3e-7 (LAMMPS `metal` 9648.533823, omniMD
9648.532586 Å² u/ps² per eV). With that cancelled the separation falls by six orders of magnitude, so the constant
causes nearly all of it. Over 100 ps every pair separates to 0.2 to 0.3 Å, the size of thermal motion, after 13 to 27 ps, as chaotic
trajectories do, omniMD's own pairs of precisions included.

## Not covered

- One system and one model. The larger case of the rule (hydroxyapatite surface with water and CO2, 169 atoms),
  planned if the budget allowed, was not run.
- NVE only, one timestep, one GPU, under WSL2. No timing: the machine carried other jobs.
- Energy conservation says that the integrator and the forces belong together. It does not qualify the model.
