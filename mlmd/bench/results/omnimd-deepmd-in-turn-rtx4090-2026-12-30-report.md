# omniMD and DeePMD-kit timed in turn

2026-12-30T23:30:34 to 2026-12-31T01:09:22; ended because: complete.

- block A counts
- block B counts
- block C counts

Made with:

- new build: commit baa9db40e3ce89c8dd5706da4ff593807dbec364, evaluator sha256 938a5869c32a565012eb534fb3a65b2c90be57b4913a778e2060d026b85dc3cb, engine sha256 1b15ab524ec92ba5224c5e7b25a507ebd4420c92cbe6f7136d2a7ea85a4b87e5
- old build: evaluator sha256 e06fc6c2427811d925396c130e43b1fd97576b8cd2768e43fdc6e334c558780e; that of 2026-11-22 (omnimd-native-gpu-eval of 04ac051 (shawn_dev, run/prev-04ac051)): e06fc6c2427811d925396c130e43b1fd97576b8cd2768e43fdc6e334c558780e
- DeePMD-kit image: sha256:452bf3f7bb47b6f21f64f6b735b2a1500037b379d0620b3ef040b20bbf7ea319
- driver: 617.42; on 2026-11-22: NVIDIA GeForce RTX 4090, 617.42, 24564 MiB, 3105 MHz
- the watcher looked: every 5 s

Times: least / median / largest (number of samples), ms per evaluation, in C per step.

Float32 is not the same thing in the two programs: DeePMD-kit computes geometry, networks and forces in float32 and
sums energy and virial in float64; omniMD keeps geometry, sums, forces and virial in float64.

## A, water, se_e2_a

| Case | omniMD, new | omniMD, old | DeePMD-kit, clock in MHz | omniMD, new again | control | DeePMD-kit over omniMD, by the least | by the medians | more than 5 % apart |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| se_e2_a 192 float64 nets | 1.10 / 1.10 / 1.11 (5) | 1.15 / 1.15 / 1.16 (5) | 9.97 / 10.1 / 10.6 (5), 2,775 | 1.09 / 1.10 / 1.11 (5) | -0.4% | 9.1 | 9.2 | no |
| se_e2_a 192 float64 tables | 0.631 / 0.632 / 0.639 (5) | 0.675 / 0.679 / 0.688 (5) | 7.74 / 7.81 / 7.93 (5), 2,775 | 0.628 / 0.630 / 0.637 (5) | -0.4% | 12.3 | 12.4 | no |
| se_e2_a 192 float32 nets | 0.220 / 0.222 / 0.230 (5) | 0.231 / 0.236 / 0.240 (5) | 7.97 / 8.06 / 8.17 (5), 2,520 | 0.221 / 0.222 / 0.229 (5) | +0.6% | 36.3 | 36.4 | no |
| se_e2_a 192 float32 tables | 0.164 / 0.166 / 0.166 (5) | 0.172 / 0.173 / 0.174 (5) | 6.86 / 6.92 / 7.19 (5), 2,520 | 0.165 / 0.166 / 0.166 (5) | +0.1% | 41.7 | 41.7 | no |
| se_e2_a 1536 float64 nets | 7.46 / 7.50 / 7.50 (5) | 7.78 / 7.79 / 7.80 (5) | 36.8 / 37.1 / 38.3 (5), 2,775 | 7.48 / 7.49 / 7.50 (5) | +0.3% | 4.9 | 4.9 | no |
| se_e2_a 1536 float64 tables | 3.89 / 3.91 / 3.92 (5) | 4.20 / 4.20 / 4.21 (5) | 19.1 / 19.3 / 19.9 (5), 2,775 | 3.90 / 3.91 / 3.92 (5) | +0.3% | 4.9 | 4.9 | no |
| se_e2_a 1536 float32 nets | 1.10 / 1.10 / 1.12 (5) | 1.14 / 1.14 / 1.15 (5) | 10.3 / 10.5 / 10.6 (5), 2,775 | 1.11 / 1.11 / 1.12 (5) | +0.8% | 9.4 | 9.5 | no |
| se_e2_a 1536 float32 tables | 0.508 / 0.512 / 0.515 (5) | 0.577 / 0.583 / 0.585 (5) | 7.50 / 7.55 / 7.59 (5), 2,520 | 0.510 / 0.512 / 0.513 (5) | +0.5% | 14.8 | 14.8 | no |
| se_e2_a 12288 float64 nets | 57.9 / 58.2 / 58.2 (5) | 60.6 / 60.7 / 60.7 (5) | 258 / 259 / 260 (5), 2,775 | 58.0 / 58.1 / 58.2 (5) | +0.2% | 4.5 | 4.5 | no |
| se_e2_a 12288 float64 tables | 29.5 / 29.6 / 29.7 (5) | 32.1 / 32.2 / 32.2 (5) | 108 / 108 / 109 (5), 2,775 | 29.6 / 29.6 / 29.6 (5) | +0.1% | 3.7 | 3.7 | no |
| se_e2_a 12288 float32 nets | 6.65 / 6.66 / 6.66 (5) | 7.07 / 7.10 / 7.12 (5) | 55.6 / 56.1 / 56.5 (5), 2,775 | 6.64 / 6.65 / 6.66 (5) | -0.1% | 8.4 | 8.4 | no |
| se_e2_a 12288 float32 tables | 2.18 / 2.19 / 2.20 (5) | 2.90 / 2.90 / 2.93 (5) | 23.4 / 23.4 / 23.6 (5), 2,775 | 2.18 / 2.18 / 2.19 (5) | -0.1% | 10.7 | 10.7 | no |
| se_e2_a 98304 float64 nets | 462 / 462 / 462 (5) | 482 / 483 / 483 (5) | - | 462 / 462 / 462 (5) | -0.0% | - | - | - |
| se_e2_a 98304 float64 tables | 233 / 234 / 234 (5) | 255 / 255 / 255 (5) | - | 234 / 234 / 234 (5) | +0.2% | - | - | - |
| se_e2_a 98304 float32 nets | 52.4 / 52.4 / 52.5 (5) | 56.1 / 56.1 / 56.2 (5) | - | 52.3 / 52.3 / 52.4 (5) | -0.2% | - | - | - |
| se_e2_a 98304 float32 tables | 17.0 / 17.1 / 17.1 (5) | 23.2 / 23.2 / 23.4 (5) | - | 17.0 / 17.1 / 17.2 (5) | -0.1% | - | - | - |

## B, water, the other descriptors

| Case | omniMD, new | omniMD, old | DeePMD-kit, clock in MHz | omniMD, new again | control | DeePMD-kit over omniMD, by the least | by the medians | more than 5 % apart |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| se_e3 192 float64 nets | 8.56 / 8.57 / 8.57 (3) | 8.55 / 8.59 / 8.59 (3) | 82.2 / 82.3 / 82.5 (3), 2,775 | 8.56 / 8.57 / 8.57 (3) | -0.0% | 9.6 | 9.6 | no |
| se_e3 192 float64 tables | 1.05 / 1.05 / 1.06 (3) | 1.06 / 1.06 / 1.07 (3) | - | 1.05 / 1.05 / 1.06 (3) | -0.1% | - | - | - |
| se_e3 192 float32 nets | 1.80 / 1.80 / 1.81 (3) | 1.80 / 1.81 / 1.82 (3) | 25.0 / 25.0 / 25.1 (3), 2,775 | 1.79 / 1.80 / 1.81 (3) | -0.3% | 13.9 | 13.9 | no |
| se_e3 192 float32 tables | 0.387 / 0.391 / 0.397 (3) | 0.391 / 0.400 / 0.401 (3) | - | 0.388 / 0.394 / 0.397 (3) | +0.3% | - | - | - |
| se_e3 1536 float64 nets | 64.2 / 64.3 / 64.4 (3) | 64.3 / 64.4 / 64.5 (3) | - | 64.2 / 64.2 / 64.3 (3) | +0.0% | - | - | - |
| se_e3 1536 float64 tables | 6.16 / 6.17 / 6.20 (3) | 6.22 / 6.23 / 6.23 (3) | - | 6.17 / 6.17 / 6.17 (3) | +0.1% | - | - | - |
| se_e3 1536 float32 nets | 12.2 / 12.2 / 12.3 (3) | 12.3 / 12.3 / 12.3 (3) | 192 / 192 / 192 (3), 2,760 | 12.2 / 12.2 / 12.2 (3) | -0.1% | 15.7 | 15.7 | no |
| se_e3 1536 float32 tables | 2.08 / 2.09 / 2.10 (3) | 2.13 / 2.14 / 2.15 (3) | - | 2.10 / 2.10 / 2.11 (3) | +0.8% | - | - | - |
| se_e3 98304 float32 nets | 757 / 758 / 758 (3) | 761 / 762 / 763 (3) | - | 757 / 757 / 757 (3) | -0.1% | - | - | - |
| se_e3 98304 float32 tables | 127 / 127 / 127 (3) | 131 / 131 / 132 (3) | - | 127 / 127 / 127 (3) | +0.0% | - | - | - |
| hybrid 192 float32 nets | 0.275 / 0.275 / 0.279 (3) | 0.278 / 0.279 / 0.281 (3) | 9.83 / 9.84 / 9.97 (3), 2,520 | 0.275 / 0.280 / 0.282 (3) | +0.0% | 35.7 | 35.7 | no |
| hybrid 192 float32 tables | 0.208 / 0.208 / 0.211 (3) | 0.211 / 0.212 / 0.212 (3) | 7.98 / 8.30 / 8.44 (3), 2,520 | 0.208 / 0.208 / 0.223 (3) | -0.1% | 38.4 | 39.8 | no |
| hybrid 1536 float32 nets | 1.28 / 1.30 / 1.30 (3) | 1.31 / 1.31 / 1.32 (3) | 12.4 / 12.6 / 13.2 (3), 2,775 | 1.29 / 1.29 / 1.30 (3) | +0.3% | 9.7 | 9.7 | no |
| hybrid 1536 float32 tables | 0.781 / 0.783 / 0.797 (3) | 0.825 / 0.830 / 0.831 (3) | 9.17 / 9.31 / 9.49 (3), 2,670 | 0.790 / 0.795 / 0.804 (3) | +1.2% | 11.7 | 11.9 | no |
| hybrid 12288 float32 nets | 7.80 / 7.81 / 7.82 (3) | 8.28 / 8.30 / 8.32 (3) | 67.7 / 68.8 / 68.8 (3), 2,775 | 7.80 / 7.82 / 7.83 (3) | +0.0% | 8.7 | 8.8 | no |
| hybrid 12288 float32 tables | 4.16 / 4.17 / 4.17 (3) | 4.62 / 4.64 / 4.67 (3) | 30.9 / 31.3 / 31.6 (3), 2,775 | 4.16 / 4.16 / 4.17 (3) | +0.0% | 7.4 | 7.5 | no |
| hybrid 98304 float32 nets | 61.2 / 61.2 / 61.2 (3) | 65.5 / 65.6 / 65.6 (3) | - | 61.2 / 61.2 / 61.2 (3) | -0.1% | - | - | - |
| hybrid 98304 float32 tables | 32.5 / 32.5 / 32.6 (3) | 36.8 / 36.9 / 36.9 (3) | - | 32.5 / 32.5 / 32.5 (3) | +0.0% | - | - | - |
| hybrid_e3 192 float32 nets | 0.412 / 0.420 / 0.437 (3) | 0.417 / 0.420 / 0.420 (3) | 11.2 / 11.6 / 11.9 (3), 2,775 | 0.412 / 0.416 / 0.428 (3) | -0.1% | 27.1 | 27.7 | no |
| hybrid_e3 192 float32 tables | 0.231 / 0.231 / 0.236 (3) | 0.238 / 0.239 / 0.239 (3) | - | 0.232 / 0.232 / 0.233 (3) | +0.5% | - | - | - |
| hybrid_e3 1536 float32 nets | 2.45 / 2.46 / 2.48 (3) | 2.48 / 2.49 / 2.50 (3) | 32.9 / 33.0 / 33.5 (3), 2,775 | 2.43 / 2.44 / 2.47 (3) | -0.9% | 13.4 | 13.4 | no |
| hybrid_e3 1536 float32 tables | 0.797 / 0.816 / 0.835 (3) | 0.865 / 0.866 / 0.883 (3) | - | 0.794 / 0.796 / 0.805 (3) | -0.4% | - | - | - |
| hybrid_e3 12288 float32 nets | 16.8 / 16.8 / 16.8 (3) | 17.2 / 17.2 / 17.2 (3) | - | 16.8 / 16.8 / 16.8 (3) | -0.0% | - | - | - |
| hybrid_e3 12288 float32 tables | 4.08 / 4.09 / 4.09 (3) | 4.79 / 4.81 / 4.81 (3) | - | 4.07 / 4.07 / 4.08 (3) | -0.3% | - | - | - |

Directly under the README's table:

- LAMMPS holds the atoms and never rebuilds its neighbor list, but that list reaches out to 8 angstrom.
- The machine of Docker is held to no cores, omniMD to the performance cores.
- Median clock of the card with se_e2_a at 192 atoms: omniMD in float64 2,760 MHz, omniMD in float32 2,760 MHz, DeePMD-kit in float64 2,775 MHz, DeePMD-kit in float32 2,520 MHz.
- At 192 atoms most of a DeePMD-kit step does not depend on the number of atoms.

## The new build against the old, by the least

| Case | old | new | the new build is |
| --- | ---: | ---: | ---: |
| se_e2_a 192 float64 nets | 1.15 | 1.10 | -4.1%, no change shown |
| se_e2_a 192 float64 tables | 0.675 | 0.631 | -6.5%, faster |
| se_e2_a 192 float32 nets | 0.231 | 0.220 | -4.7%, no change shown |
| se_e2_a 192 float32 tables | 0.172 | 0.164 | -4.6%, no change shown |
| se_e2_a 1536 float64 nets | 7.78 | 7.46 | -4.2%, faster |
| se_e2_a 1536 float64 tables | 4.20 | 3.89 | -7.2%, faster |
| se_e2_a 1536 float32 nets | 1.14 | 1.10 | -3.4%, faster |
| se_e2_a 1536 float32 tables | 0.577 | 0.508 | -12.1%, faster |
| se_e2_a 12288 float64 nets | 60.6 | 57.9 | -4.4%, faster |
| se_e2_a 12288 float64 tables | 32.1 | 29.5 | -8.1%, faster |
| se_e2_a 12288 float32 nets | 7.07 | 6.65 | -6.0%, faster |
| se_e2_a 12288 float32 tables | 2.90 | 2.18 | -24.7%, faster |
| se_e2_a 98304 float64 nets | 482 | 462 | -4.1%, faster |
| se_e2_a 98304 float64 tables | 255 | 233 | -8.3%, faster |
| se_e2_a 98304 float32 nets | 56.1 | 52.4 | -6.6%, faster |
| se_e2_a 98304 float32 tables | 23.2 | 17.0 | -26.6%, faster |
| se_e3 192 float64 nets | 8.55 | 8.56 | +0.2%, no change shown |
| se_e3 192 float64 tables | 1.06 | 1.05 | -0.5%, no change shown |
| se_e3 192 float32 nets | 1.80 | 1.80 | -0.0%, no change shown |
| se_e3 192 float32 tables | 0.391 | 0.387 | -1.1%, no change shown |
| se_e3 1536 float64 nets | 64.3 | 64.2 | -0.2%, no change shown |
| se_e3 1536 float64 tables | 6.22 | 6.16 | -0.9%, no change shown |
| se_e3 1536 float32 nets | 12.3 | 12.2 | -0.3%, no change shown |
| se_e3 1536 float32 tables | 2.13 | 2.08 | -2.3%, faster |
| se_e3 98304 float32 nets | 761 | 757 | -0.5%, no change shown |
| se_e3 98304 float32 tables | 131 | 127 | -3.5%, faster |
| hybrid 192 float32 nets | 0.278 | 0.275 | -1.1%, no change shown |
| hybrid 192 float32 tables | 0.211 | 0.208 | -1.6%, no change shown |
| hybrid 1536 float32 nets | 1.31 | 1.28 | -1.9%, no change shown |
| hybrid 1536 float32 tables | 0.825 | 0.781 | -5.4%, faster |
| hybrid 12288 float32 nets | 8.28 | 7.80 | -5.8%, faster |
| hybrid 12288 float32 tables | 4.62 | 4.16 | -9.9%, faster |
| hybrid 98304 float32 nets | 65.5 | 61.2 | -6.5%, faster |
| hybrid 98304 float32 tables | 36.8 | 32.5 | -11.7%, faster |
| hybrid_e3 192 float32 nets | 0.417 | 0.412 | -1.1%, no change shown |
| hybrid_e3 192 float32 tables | 0.238 | 0.231 | -2.9%, no change shown |
| hybrid_e3 1536 float32 nets | 2.48 | 2.45 | -1.1%, no change shown |
| hybrid_e3 1536 float32 tables | 0.865 | 0.797 | -7.9%, faster |
| hybrid_e3 12288 float32 nets | 17.2 | 16.8 | -2.6%, faster |
| hybrid_e3 12288 float32 tables | 4.79 | 4.08 | -14.9%, faster |

## Old build and DeePMD-kit against 2026-11-22, by the least

What the day, the driver and the changed protocol do together. Changed are: a container for each case, about 5 s of steps for DeePMD-kit where their number was fixed, a sample thrown away at the head of each slot, and the watcher.

| Case | old build, 2026-11-22 | now | change | DeePMD-kit, 2026-11-22 | now | change |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| se_e2_a 192 float64 nets | 1.24 | 1.15 | -7.8%, faster | 10.9 | 9.97 | -8.2%, faster |
| se_e2_a 192 float64 tables | 0.721 | 0.675 | -6.5%, faster | 8.38 | 7.74 | -7.7%, faster |
| se_e2_a 192 float32 nets | 0.243 | 0.231 | -5.3%, faster | 8.46 | 7.97 | -5.8%, faster |
| se_e2_a 192 float32 tables | 0.184 | 0.172 | -6.5%, faster | 7.21 | 6.86 | -4.9%, no change shown |
| se_e2_a 1536 float64 nets | 8.38 | 7.78 | -7.1%, faster | 39.7 | 36.8 | -7.3%, faster |
| se_e2_a 1536 float64 tables | 4.54 | 4.20 | -7.6%, faster | 20.7 | 19.1 | -7.7%, faster |
| se_e2_a 1536 float32 nets | 1.26 | 1.14 | -9.5%, faster | 11.0 | 10.3 | -6.8%, faster |
| se_e2_a 1536 float32 tables | 0.655 | 0.577 | -11.9%, faster | 8.05 | 7.50 | -6.9%, faster |
| se_e2_a 12288 float64 nets | 65.6 | 60.6 | -7.7%, faster | 277 | 258 | -6.8%, faster |
| se_e2_a 12288 float64 tables | 34.8 | 32.1 | -7.7%, faster | 115 | 108 | -5.9%, faster |
| se_e2_a 12288 float32 nets | 7.68 | 7.07 | -7.9%, faster | 59.1 | 55.6 | -5.9%, faster |
| se_e2_a 12288 float32 tables | 3.08 | 2.90 | -5.9%, faster | 23.9 | 23.4 | -2.4%, faster |
| se_e2_a 98304 float64 nets | 522 | 482 | -7.7%, faster | - | - | - |
| se_e2_a 98304 float64 tables | 275 | 255 | -7.5%, faster | - | - | - |
| se_e2_a 98304 float32 nets | 60.3 | 56.1 | -7.0%, faster | - | - | - |
| se_e2_a 98304 float32 tables | 24.6 | 23.2 | -5.6%, faster | - | - | - |
| se_e3 192 float64 nets | 9.42 | 8.55 | -9.3%, faster | 88.5 | 82.2 | -7.1%, faster |
| se_e3 192 float64 tables | 1.13 | 1.06 | -6.2%, faster | - | - | - |
| se_e3 192 float32 nets | 1.93 | 1.80 | -7.1%, faster | 27.5 | 25.0 | -9.1%, faster |
| se_e3 192 float32 tables | 0.415 | 0.391 | -5.8%, faster | - | - | - |
| se_e3 1536 float64 nets | 70.1 | 64.3 | -8.3%, faster | - | - | - |
| se_e3 1536 float64 tables | 6.70 | 6.22 | -7.2%, faster | - | - | - |
| se_e3 1536 float32 nets | 13.4 | 12.3 | -8.5%, faster | 209 | 192 | -8.2%, faster |
| se_e3 1536 float32 tables | 2.34 | 2.13 | -8.9%, faster | - | - | - |
| se_e3 98304 float32 nets | 833 | 761 | -8.6%, faster | - | - | - |
| se_e3 98304 float32 tables | 143 | 131 | -8.2%, faster | - | - | - |
| hybrid 192 float32 nets | 0.299 | 0.278 | -7.0%, faster | 11.0 | 9.83 | -11.0%, faster |
| hybrid 192 float32 tables | 0.228 | 0.211 | -7.3%, faster | 9.07 | 7.98 | -12.0%, faster |
| hybrid 1536 float32 nets | 1.46 | 1.31 | -10.3%, faster | 13.8 | 12.4 | -10.1%, faster |
| hybrid 1536 float32 tables | 0.922 | 0.825 | -10.5%, faster | 9.76 | 9.17 | -6.1%, faster |
| hybrid 12288 float32 nets | 9.03 | 8.28 | -8.3%, faster | 72.2 | 67.7 | -6.3%, faster |
| hybrid 12288 float32 tables | 5.03 | 4.62 | -8.1%, faster | 32.3 | 30.9 | -4.4%, faster |
| hybrid 98304 float32 nets | 70.8 | 65.5 | -7.5%, faster | - | - | - |
| hybrid 98304 float32 tables | 39.6 | 36.8 | -7.1%, faster | - | - | - |
| hybrid_e3 192 float32 nets | 0.447 | 0.417 | -6.8%, faster | 12.3 | 11.2 | -9.0%, faster |
| hybrid_e3 192 float32 tables | 0.259 | 0.238 | -8.1%, faster | - | - | - |
| hybrid_e3 1536 float32 nets | 2.73 | 2.48 | -9.3%, faster | 35.8 | 32.9 | -8.0%, faster |
| hybrid_e3 1536 float32 tables | 0.974 | 0.865 | -11.2%, faster | - | - | - |
| hybrid_e3 12288 float32 nets | 18.7 | 17.2 | -8.2%, faster | - | - | - |
| hybrid_e3 12288 float32 tables | 5.13 | 4.79 | -6.6%, faster | - | - | - |

## DeePMD-kit, not run again

- se_e3 1536 float64 nets: no result within 1500 s; stopped (2026-11-22)
- se_e2_a 98304 float64 nets: out of memory (2026-11-22)
- se_e2_a 98304 float32 nets: out of memory (2026-11-22)
- se_e2_a 98304 float64 tables: out of memory (2026-11-22)
- se_e2_a 98304 float32 tables: out of memory (2026-11-22)
- hybrid 98304 float32 nets: out of memory (2026-11-22)
- hybrid 98304 float32 tables: out of memory (2026-11-22)
- hybrid_e3 at 12,288 atoms: no result within 300 s on 2026-11-16
- se_e3 at 98,304 atoms: stopped with a TorchScript error on 2026-11-15
- tables of se_e3, alone and in hybrid_e3: they do not reproduce DeePMD-kit's own nets (2026-11-16) and were never a baseline

## C, dynamics of a trained HAP model, NVT at 300 K, steps of 0.5 fs

| Case | omniMD, new | DeePMD-kit skin 0, clock in MHz | DeePMD-kit skin 2, clock in MHz | omniMD, new again | control | DeePMD-kit over omniMD, by the least | by the medians | more than 5 % apart | the ratios are of | omniMD, new, ns per day | DeePMD-kit skin 0, ns per day | DeePMD-kit skin 2, ns per day |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| hap 88 float64 nets | 0.612 / 0.613 / 0.619 (5) | 10.4 / 10.7 / 11.7 (5), 2,775 | 10.0 / 10.1 / 10.2 (5), 2,775 | 0.609 / 0.611 / 0.620 (5) | -0.5% | 16.4 | 16.6 | no | DeePMD-kit skin 2 | 70.6 | 4.2 | 4.3 |
| hap 88 float64 tables | 0.356 / 0.360 / 0.365 (5) | - | - | 0.359 / 0.364 / 0.364 (5) | +0.9% | - | - | - | - | 121.3 | - | - |
| hap 88 float32 nets | 0.155 / 0.156 / 0.157 (5) | - | - | 0.156 / 0.157 / 0.160 (5) | +0.3% | - | - | - | - | 278.2 | - | - |
| hap 88 float32 tables | 0.130 / 0.131 / 0.132 (5) | - | - | 0.131 / 0.131 / 0.131 (5) | +0.7% | - | - | - | - | 332.3 | - | - |
| hap 169 float64 nets | 1.09 / 1.09 / 1.10 (5) | 13.8 / 13.9 / 14.3 (5), 2,775 | 13.1 / 13.3 / 13.5 (5), 2,775 | 1.09 / 1.09 / 1.09 (5) | +0.2% | 12.1 | 12.2 | no | DeePMD-kit skin 2 | 39.8 | 3.1 | 3.3 |
| hap 169 float64 tables | 0.645 / 0.653 / 0.656 (5) | - | - | 0.643 / 0.653 / 0.655 (5) | -0.2% | - | - | - | - | 67.0 | - | - |
| hap 169 float32 nets | 0.206 / 0.208 / 0.211 (5) | - | - | 0.208 / 0.208 / 0.209 (5) | +0.6% | - | - | - | - | 209.3 | - | - |
| hap 169 float32 tables | 0.163 / 0.164 / 0.164 (5) | - | - | 0.164 / 0.165 / 0.166 (5) | +0.4% | - | - | - | - | 265.2 | - | - |
| hap 224 float64 nets | 1.32 / 1.32 / 1.33 (5) | 12.7 / 12.8 / 13.0 (5), 2,775 | 12.0 / 12.0 / 12.2 (5), 2,775 | 1.32 / 1.33 / 1.33 (5) | +0.1% | 9.1 | 9.1 | no | DeePMD-kit skin 2 | 32.6 | 3.4 | 3.6 |
| hap 224 float64 tables | 0.665 / 0.675 / 0.679 (5) | - | - | 0.668 / 0.671 / 0.672 (5) | +0.5% | - | - | - | - | 65.0 | - | - |
| hap 224 float32 nets | 0.243 / 0.254 / 0.260 (5) | - | - | 0.243 / 0.244 / 0.251 (5) | +0.1% | - | - | - | - | 177.9 | - | - |
| hap 224 float32 tables | 0.181 / 0.182 / 0.183 (5) | - | - | 0.182 / 0.183 / 0.193 (5) | +0.3% | - | - | - | - | 238.0 | - | - |

DeePMD-kit runs the frozen TensorFlow graph with float64 nets, twice: with a neighbor skin of 0, as the HAP pipeline
does, and with LAMMPS' default skin of 2 angstrom, all else alike. The ratios are those of the row that is faster by the
least, also by the medians, to omniMD's float64 nets.
omniMD's rows with tables, and those in float32, have no counterpart of DeePMD-kit and no ratio.

Also for the README: DeePMD-kit can compress such a graph, which was neither timed nor checked here. So C compares nets
with nets and is not DeePMD-kit's fastest possible setting.

To hold beside its times with a skin of 0, those of the HAP runs on 2026-11-10: 13.6 ms per step at 88 atoms, 15.7 at
169 and 14.6 at 224 (`hap-lammps-rtx4090-2026-11-10.csv`; one model, their own starting structures, 2,000 steps after
100 untimed ones).

## Clocks

- new: median clock of a sample 2,745 to 2,775 MHz, at most 69 degrees
- old: median clock of a sample 2,745 to 2,775 MHz, at most 70 degrees
- deepmd: median clock of a sample 2,520 to 2,775 MHz, at most 57 degrees
- new again: median clock of a sample 2,745 to 2,775 MHz, at most 69 degrees
- deepmd skin 0: median clock of a sample 2,775 to 2,790 MHz, at most 47 degrees
- deepmd skin 2: median clock of a sample 2,775 to 2,775 MHz, at most 47 degrees

## Thrown away

54 samples at the head of a slot or of the repeats, as planned. Beside them:

- C, round 1, deepmd skin 2, hap 88 float64 nets, 2026-12-31T00:31:10: other programs above 1.5 cores for 10 s
- C, round 3, new, hap 224 float32 tables, 2026-12-31T00:45:40: other programs above 1.5 cores for 10 s
- C, round 3, deepmd skin 0, hap 88 float64 nets, a head, 2026-12-31T00:45:43: other programs above 1.5 cores for 10 s
- pilot of deepmd, se_e2_a 12288 float32 tables, 2026-12-30T23:34:38: other programs above 1.5 cores for 10 s
- pilot of deepmd, se_e2_a 12288 float32 tables, 2026-12-30T23:34:45: other programs above 1.5 cores for 10 s
- pilot of deepmd, se_e2_a 12288 float32 tables, 2026-12-30T23:34:52: other programs above 1.5 cores for 10 s

## Pauses

- 2026-12-30T23:34:58: three samples in a row: other programs above 1.5 cores for 10 s

Waited for a quiet machine:

- 2026-12-30T23:30:34 to 2026-12-30T23:32:27: no answer: containers; other programs have not been quiet for a minute
- 2026-12-30T23:34:58 to 2026-12-30T23:36:41: other programs have not been quiet for a minute

## Cases not measured

None.

## All starts, the trials included

- 2026-12-30T05:18:14 trial trial-1.json, manifest sha256 ad42ba7b1e8534c8f63786c40be45937eb312f34d76ec038578516692ebf9990
- trial trial-1.json got as far as samples
- trial trial-1.json ended: complete; cost of the watcher: new -0.38% (error 0.29%, 10 pairs), deepmd +0.44% (error 0.93%, 10 pairs)
- 2026-12-30T05:32:16 dry dry-1.json, manifest sha256 ad42ba7b1e8534c8f63786c40be45937eb312f34d76ec038578516692ebf9990
- dry dry-1.json got as far as samples
- dry dry-1.json ended: complete
- 2026-12-30T05:51:51 dry dry-1b.json, manifest sha256 ad42ba7b1e8534c8f63786c40be45937eb312f34d76ec038578516692ebf9990
- dry dry-1b.json got as far as samples
- dry dry-1b.json ended: complete
- 2026-12-30T11:14:39 trial trial-1c.json, manifest sha256 0ccf32ea7dc5c4d443175c0eeb2dbc20ad09ed4267a790ce50e96fe549ede06a
- trial trial-1c.json got as far as samples
- trial trial-1c.json ended: complete; cost of the watcher: new -0.11% (error 0.22%, 10 pairs), deepmd -0.40% (error 0.54%, 10 pairs)
- 2026-12-30T11:27:33 dry dry-1c.json, manifest sha256 0ccf32ea7dc5c4d443175c0eeb2dbc20ad09ed4267a790ce50e96fe549ede06a
- dry dry-1c.json got as far as samples
- dry dry-1c.json ended: complete
- 2026-12-30T12:52:59 dry dry-1d.json, manifest sha256 ee7764187d9675e5ab7020df9c01becc3043e28b7279aeaac8beff76795fe1ff
- dry dry-1d.json got as far as samples
- dry dry-1d.json ended: complete
- 2026-12-30T14:31:32 dry unit8-dry-2.json, manifest sha256 910f79a73b32c68c94ad16cf84e18427dd4adc8fc3b398e0b18438b772df25d0
- dry unit8-dry-2.json got as far as samples
- dry unit8-dry-2.json ended: complete
- 2026-12-30T23:30:29 run unit8-run-1.json, manifest sha256 910f79a73b32c68c94ad16cf84e18427dd4adc8fc3b398e0b18438b772df25d0

Entries of the driver in the System log that end nothing ("FECS Exception: Logging error"): 0.
Looks without an answer: the card 0, Docker 14. A later answer settled what ran meanwhile, unless none came for 60 s: then the card paused the session and Docker ended it.

## Not alike

- In A and B LAMMPS holds the atoms and never rebuilds its neighbor list, but that list reaches out to 8 angstrom
  (LAMMPS' default skin of 2 angstrom; no other was tried there); omniMD searches the neighbors in every evaluation.
- Alike in this: both form the virial of the whole system in every step. LAMMPS' pair style asks DeePMD-kit for it with
  the energy and the forces each time (read in the source of v3.1.3: `pair_deepmd.cpp`, and for the PyTorch backend
  `DeepPotPT.cc` and `transform_output.py`).
- DeePMD-kit is release 3.1.3. The newer 3.2.0 was known (`mlmd/deepmd/BACKEND_GUIDE.md`) and was not timed.
- DeePMD-kit's backend is PyTorch in A and B and TensorFlow in C. In A and B it was run in one way only: that backend,
  the default skin, the image's threads, one rank. TensorFlow and other numbers of threads were not tried on these cases,
  so A and B too are not shown to be its fastest setting.
- The networks of A and B are untrained. omniMD's tables are as long as the network needs, and there they are short: 178
  pieces in float32 and 1,350 in float64 for the model of A, 366 to 673 and 2,688 to 4,344 for those of B, against 5,659
  and 44,096 for the model of C. What that does to a whole evaluation was not measured. A probe of the lookup alone
  (2026-11-21, 178 against 4,576 pieces, float32) took 18 % longer with the longer table at pieces in random order and 6 %
  less in runs of 64 rows. There is no ratio with tables for a trained model.
- omniMD's thresholds were set on this card, some of them with these frames of water; in A and B DeePMD-kit runs as its image
  has it.
- DeePMD-kit runs on Linux in Docker, whose machine is held to no cores and may land on the efficiency cores; omniMD
  runs on Windows, held to the performance cores.
- The desktop's own programs kept about one processor busy (median 1.04 in ten minutes of the idle desktop, 2026-12-30).
  Only more than 1.5 for 10 s takes a sample away. What such a load does to the times of each program was not measured.
  The largest one of the session is in the record, beside the samples it took. Docker's own programs on Windows are not
  counted as others while a container of DeePMD-kit runs: they are a part of what running it in Docker costs.
  What Windows itself (`System`) copies on the card is not counted as others' either while the session goes, beside both programs.
- The least clock of the card, 2,700 MHz, is asked of omniMD's samples only. At 192 atoms in float32 DeePMD-kit loads
  the card by a third with se_e2_a and with the hybrid without se_e3, and the card then runs slower by itself; those
  samples count.
- The two float32, as said above the tables.
- The tables are of different kinds: uniform steps in DeePMD-kit, pieces of uneven length in omniMD.
- DeePMD-kit's threads: the image's defaults in A and B; in C 2 of OpenMP, 2 within and 1 between operations.
- In C the thermostats differ: Nose-Hoover (LAMMPS' `fix nvt`) and omniMD's CSVR.
- In C LAMMPS makes a new neighbor list in every step with a skin of 0, as in the HAP runs, and when an atom has moved
  1 angstrom with its default skin of 2 angstrom; omniMD searches the neighbors in every step. No other skin was timed.
- In C 500 untimed steps come before LAMMPS' time, none before omniMD's.
- In C omniMD writes a frame of positions, velocities, forces and virial every 50 steps, LAMMPS one line. Both are inside
  the times.
- One card and one machine.
