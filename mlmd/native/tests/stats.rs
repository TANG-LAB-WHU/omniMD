//! Dataset statistics: closed forms, and DeePMD-kit 3.1.3 reference values
//! for a small mixed-composition dataset (`tools/make_stats_fixture.py`),
//! also for the descriptors of a hybrid
//! (`tools/make_hybrid_stats_fixture.py`).
use omnimd_ml_contract::{Frame, Units};
use omnimd_native::stats::{dpa1_env_mat_stat, energy_bias, env_mat_stat, neighbor_stat};
use omnimd_native::training_data::Dataset;

fn frame(species: &[&str], positions: &[[f64; 3]], cell: Option<[[f64; 3]; 3]>) -> Frame {
    Frame {
        species: species.iter().map(|s| s.to_string()).collect(),
        positions: positions.to_vec(),
        cell,
        units: Units::EvAngstrom,
    }
}

fn types(names: &[&str]) -> Vec<String> {
    names.iter().map(|s| s.to_string()).collect()
}

fn cube(length: f64) -> Option<[[f64; 3]; 3]> {
    Some([[length, 0.0, 0.0], [0.0, length, 0.0], [0.0, 0.0, length]])
}

#[test]
fn neighbor_stat_counts_periodic_images() {
    // One atom in a 3 Å cube, cutoff 3.5 Å: its six nearest images.
    let single = frame(&["O"], &[[0.2, 0.3, 0.4]], cube(3.0));
    let stat = neighbor_stat(&[&single], &types(&["O", "H"]), 3.5).unwrap();
    assert_eq!(stat.max_nbor_size, [6, 0]);
    assert!((stat.min_nbor_dist - 3.0).abs() < 1e-12);
    // Cutoff past the face diagonal (4.24 Å): 6 + 12 images.
    let stat = neighbor_stat(&[&single], &types(&["O", "H"]), 4.3).unwrap();
    assert_eq!(stat.max_nbor_size, [18, 0]);

    // The largest count and the smallest distance are taken over all frames.
    let dimer = frame(&["O", "H"], &[[0.0; 3], [0.0, 0.0, 0.9]], None);
    let stat = neighbor_stat(&[&single, &dimer], &types(&["O", "H"]), 3.5).unwrap();
    assert_eq!(stat.max_nbor_size, [6, 1]);
    assert!((stat.min_nbor_dist - 0.9).abs() < 1e-12);
    // 6 and 1 neighbors at factor 1.1: 6.6 -> 6 -> 8, 1.1 -> 1 -> 4.
    assert_eq!(stat.auto_sel(1.1), [8, 4]);

    // No pair within the cutoff: nothing to report, not an error.
    let far = frame(&["O", "H"], &[[0.0; 3], [0.0, 0.0, 9.0]], None);
    let stat = neighbor_stat(&[&far], &types(&["O", "H"]), 3.5).unwrap();
    assert_eq!(stat.max_nbor_size, [0, 0]);
    assert!(stat.min_nbor_dist.is_infinite());

    assert!(neighbor_stat(&[&dimer], &types(&["O"]), 3.5).is_err());
    assert!(neighbor_stat(&[&dimer], &types(&["O", "H"]), 0.0).is_err());
}

#[test]
fn env_mat_stat_matches_the_dimer_closed_form() {
    // O-H along x at 2 Å, rcut 4, rcut_smth 1: u = 1/3.
    let dimer = frame(&["O", "H"], &[[0.0; 3], [2.0, 0.0, 0.0]], None);
    let u: f64 = 1.0 / 3.0;
    let s = (u.powi(3) * (-6.0 * u * u + 15.0 * u - 10.0) + 1.0) / 2.0;
    // Three slots per atom (sel [1, 2]), one filled: s for the radial part,
    // (±s, 0, 0) for the angular part, zeros elsewhere.
    let stats = env_mat_stat(&[&dimer], &types(&["O", "H"]), 4.0, 1.0, &[1, 2]).unwrap();
    for normalization in &stats {
        let mean = s / 3.0;
        assert!((normalization.mean[0] - mean).abs() < 1e-15);
        assert_eq!(normalization.mean[1..], [0.0; 3]);
        let radial = (s * s / 3.0 - mean * mean).sqrt();
        assert!((normalization.std[0] - radial).abs() < 1e-15);
        let angular = (s * s / 9.0 - (s / 9.0).powi(2)).sqrt();
        for a in 1..4 {
            assert!((normalization.std[a] - angular).abs() < 1e-15);
        }
    }

    // A type with no atoms gets DeePMD's defaults; tiny spreads are clamped.
    let stats = env_mat_stat(&[&dimer], &types(&["O", "H", "C"]), 4.0, 1.0, &[1, 1, 1]).unwrap();
    assert_eq!((stats[2].mean, stats[2].std), ([0.0; 4], [0.1; 4]));
    let lonely = frame(&["O"], &[[0.0; 3]], None);
    let stats = env_mat_stat(&[&lonely], &types(&["O"]), 4.0, 1.0, &[4]).unwrap();
    assert_eq!((stats[0].mean, stats[0].std), ([0.0; 4], [0.01; 4]));

    // sel keeps the nearest: with sel [0, 1] only the H at 1 Å counts for O.
    let trimer = frame(
        &["O", "H", "H"],
        &[[0.0; 3], [1.0, 0.0, 0.0], [0.0, 3.0, 0.0]],
        None,
    );
    let near = env_mat_stat(&[&trimer], &types(&["O", "H"]), 4.0, 0.5, &[0, 1]).unwrap();
    let u: f64 = 0.5 / 3.5;
    let s = u.powi(3) * (-6.0 * u * u + 15.0 * u - 10.0) + 1.0;
    assert!((near[0].mean[0] - s).abs() < 1e-15);

    // DeePMD-kit 3 selection: the nearest sum(sel) = 2 neighbors of C are the
    // two H, so the O at 2 Å is crowded out although sel[O] = 1 has room, and
    // the per-type cap then keeps only the H at 1 Å.
    let crowded = frame(
        &["C", "H", "H", "O"],
        &[[0.0; 3], [1.0, 0.0, 0.0], [0.0, 1.5, 0.0], [0.0, 0.0, 2.0]],
        None,
    );
    let stats = env_mat_stat(&[&crowded], &types(&["C", "H", "O"]), 4.0, 0.5, &[0, 1, 1]).unwrap();
    assert!((stats[0].mean[0] - s / 2.0).abs() < 1e-15);

    assert!(env_mat_stat(&[&dimer], &types(&["O", "H"]), 4.0, 4.0, &[1, 1]).is_err());
    assert!(env_mat_stat(&[&dimer], &types(&["O", "H"]), 4.0, 1.0, &[1]).is_err());
}

/// The slots of dpa1 are for neighbors of any type: the two nearest of C are
/// both H, which `env_mat_stat` could not take with `sel` 1 for H.
#[test]
fn the_slots_of_dpa1_are_for_any_type() {
    let names = types(&["C", "H", "O"]);
    let crowded = frame(
        &["C", "H", "H", "O"],
        &[[0.0; 3], [1.0, 0.0, 0.0], [0.0, 1.5, 0.0], [0.0, 0.0, 2.0]],
        None,
    );
    let s = |r: f64| {
        let u = (r - 0.5) / 3.5;
        (u.powi(3) * (-6.0 * u * u + 15.0 * u - 10.0) + 1.0) / r
    };
    // With two slots the O is not in the list; with five, two are empty.
    for (sel, nearest) in [(2, vec![s(1.0), s(1.5)]), (5, vec![s(1.0), s(1.5), s(2.0)])] {
        let stats = dpa1_env_mat_stat(&[&crowded], &names, 4.0, 0.5, sel).unwrap();
        let slots = sel as f64;
        let sum: f64 = nearest.iter().sum();
        let squares: f64 = nearest.iter().map(|s| s * s).sum();
        // The width is that about the average, which itself is not kept.
        let radial = (squares / slots - (sum / slots).powi(2)).sqrt();
        let angular = (squares / slots / 3.0 - (sum / slots / 3.0).powi(2)).sqrt();
        assert_eq!(stats[0].mean, [0.0; 4]);
        assert!((stats[0].std[0] - radial).abs() < 1e-15);
        for a in 1..4 {
            assert!((stats[0].std[a] - angular).abs() < 1e-15);
        }
    }
    // A type with no atoms has DeePMD's default.
    let water = frame(&["O", "H"], &[[0.0; 3], [1.0, 0.0, 0.0]], None);
    let stats = dpa1_env_mat_stat(&[&water], &names, 4.0, 0.5, 5).unwrap();
    assert_eq!(stats[0].std, [0.1; 4]);
    assert!(dpa1_env_mat_stat(&[&water], &names, 4.0, 0.5, 0).is_err());
    assert!(dpa1_env_mat_stat(&[&water], &names, 4.0, 4.0, 5).is_err());
}

/// Frames of several cells and compositions, against the definition written
/// out: every image within reach, the nearest `sel` of them.
#[test]
fn the_statistics_of_dpa1_are_those_of_their_definition() {
    let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("fixtures");
    let dataset = Dataset::load(root.join("stats-dataset.jsonl")).unwrap();
    let names = &dataset.header.type_map;
    let frames: Vec<&Frame> = dataset.frames.iter().map(|f| &f.frame).collect();
    let (rcut, smooth) = (4.0, 0.5);
    // Atoms of the dataset have up to 44 neighbors.
    for sel in [18, 60] {
        // Per central type: how many atoms, and the entries of their lists.
        let mut atoms = vec![0usize; names.len()];
        let mut entries = vec![Vec::<[f64; 4]>::new(); names.len()];
        let (mut cut, mut full) = (0, 0);
        for frame in &frames {
            let shifts: Vec<[f64; 3]> = match frame.cell {
                None => vec![[0.0; 3]],
                Some(cell) => (0..343)
                    .map(|k| [k / 49 - 3, k / 7 % 7 - 3, k % 7 - 3])
                    .map(|n: [i32; 3]| {
                        std::array::from_fn(|a| (0..3).map(|b| f64::from(n[b]) * cell[b][a]).sum())
                    })
                    .collect(),
            };
            for (i, center) in frame.positions.iter().enumerate() {
                let kind = names.iter().position(|n| n == &frame.species[i]).unwrap();
                let mut list: Vec<(f64, [f64; 3])> = Vec::new();
                for other in &frame.positions {
                    for shift in &shifts {
                        let d: [f64; 3] = std::array::from_fn(|a| other[a] + shift[a] - center[a]);
                        let r = d.iter().map(|x| x * x).sum::<f64>().sqrt();
                        if r > 1e-9 && r < rcut {
                            list.push((r, d));
                        }
                    }
                }
                list.sort_by(|a, b| a.0.total_cmp(&b.0));
                if list.len() > sel {
                    cut += 1;
                } else {
                    full += 1;
                }
                atoms[kind] += 1;
                for (r, d) in list.into_iter().take(sel) {
                    let u = ((r - smooth) / (rcut - smooth)).max(0.0);
                    let s = (u.powi(3) * (-6.0 * u * u + 15.0 * u - 10.0) + 1.0) / r;
                    entries[kind].push([s, s * d[0] / r, s * d[1] / r, s * d[2] / r]);
                }
            }
        }
        assert!(
            full > 0 && (cut > 0) == (sel == 18),
            "{cut} cut, {full} not"
        );
        let stats = dpa1_env_mat_stat(&frames, names, rcut, smooth, sel).unwrap();
        for (t, normalization) in stats.iter().enumerate() {
            let slots = (atoms[t] * sel) as f64;
            let width = |values: &[f64], slots: f64| {
                let mean = values.iter().sum::<f64>() / slots;
                (values.iter().map(|x| x * x).sum::<f64>() / slots - mean * mean).sqrt()
            };
            let radial: Vec<f64> = entries[t].iter().map(|e| e[0]).collect();
            let angular: Vec<f64> = entries[t].iter().flat_map(|e| e[1..].to_vec()).collect();
            let expected = [width(&radial, slots), width(&angular, 3.0 * slots)];
            assert_eq!(normalization.mean, [0.0; 4]);
            for (a, std) in normalization.std.iter().enumerate() {
                assert!((std - expected[a.min(1)]).abs() < 1e-12, "{t} {a}");
            }
        }
    }
}

/// The six nearest images of the atom of a simple cubic crystal are at one
/// distance and fill every slot: the radial entries do not vary at all.
/// Their computed variance is then zero or a rounding error of either sign,
/// and the width is the smallest one allowed, not the root of a negative
/// number.
#[test]
fn equal_entries_have_the_smallest_width() {
    for step in 0..140 {
        let length = 2.0 + 0.01 * step as f64;
        let crystal = frame(&["O"], &[[0.2, 0.3, 0.4]], cube(length));
        let stats = env_mat_stat(&[&crystal], &types(&["O"]), 3.5, 1.0, &[6]).unwrap();
        assert_eq!(stats[0].std[0], 0.01, "cube of {length} angstrom");
        assert!(stats[0].std[1..].iter().all(|std| *std >= 0.01));
    }
}

#[test]
fn energy_bias_fits_type_counts() {
    let names = types(&["O", "H"]);
    let make = |o: usize, h: usize| {
        let species: Vec<&str> = std::iter::repeat_n("O", o)
            .chain(std::iter::repeat_n("H", h))
            .collect();
        let positions: Vec<[f64; 3]> = (0..o + h).map(|i| [i as f64 * 2.0, 0.0, 0.0]).collect();
        frame(&species, &positions, None)
    };
    // Independent compositions: the bias is recovered and nothing is left.
    let frames = [make(2, 1), make(1, 3), make(4, 4)];
    let energies: Vec<f64> = [(2.0, 1.0), (1.0, 3.0), (4.0, 4.0)]
        .iter()
        .map(|(o, h)| -430.0 * o - 13.6 * h)
        .collect();
    let refs: Vec<&Frame> = frames.iter().collect();
    let fit = energy_bias(&refs, &energies, &names).unwrap();
    assert_eq!(fit.rank, 2);
    assert!((fit.bias[0] + 430.0).abs() < 1e-10 && (fit.bias[1] + 13.6).abs() < 1e-10);
    assert!(fit.std < 1e-10);

    // Water only: counts cannot separate O from H, so the minimum-norm
    // split along (1, 2) is returned and the residual spread is kept.
    let frames = [make(1, 2), make(2, 4), make(3, 6)];
    let refs: Vec<&Frame> = frames.iter().collect();
    let fit = energy_bias(&refs, &[-10.0, -20.0, -33.0], &names).unwrap();
    assert_eq!(fit.rank, 1);
    assert!((fit.bias[1] - 2.0 * fit.bias[0]).abs() < 1e-12);
    // Least squares on e = 5 b·n with n = 1, 2, 3: b = (10 + 40 + 99) / (5·14).
    assert!((fit.bias[0] + 149.0 / 70.0).abs() < 1e-12);
    assert!(fit.std > 0.1);

    assert!(energy_bias(&refs, &[1.0], &names).is_err());
}

#[derive(serde::Deserialize)]
struct Reference {
    rcut: f64,
    rcut_smth: f64,
    sel: Vec<usize>,
    min_nbor_dist: f64,
    max_nbor_size: Vec<usize>,
    davg: Vec<[f64; 4]>,
    dstd: Vec<[f64; 4]>,
    energy_bias: Vec<f64>,
    energy_std: f64,
}

#[derive(serde::Deserialize)]
struct Dpa1Reference {
    rcut: f64,
    rcut_smth: f64,
    type_map: Vec<String>,
    cases: Vec<Dpa1Widths>,
}

#[derive(serde::Deserialize)]
struct Dpa1Widths {
    sel: usize,
    dstd: Vec<[f64; 4]>,
}

/// With lists that the slots cut (18) and that they hold (60).
#[test]
fn the_widths_of_dpa1_match_deepmd_reference() {
    let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("fixtures");
    let dataset = Dataset::load(root.join("stats-dataset.jsonl")).unwrap();
    let reference: Dpa1Reference = serde_json::from_str(
        &std::fs::read_to_string(root.join("dpa1-stats-deepmd-reference.json")).unwrap(),
    )
    .unwrap();
    let names = &dataset.header.type_map;
    assert_eq!(names, &reference.type_map);
    let frames: Vec<&Frame> = dataset.frames.iter().map(|f| &f.frame).collect();
    let slots: Vec<usize> = reference.cases.iter().map(|c| c.sel).collect();
    assert_eq!(slots, [18, 60]);
    for case in &reference.cases {
        let (rcut, smooth) = (reference.rcut, reference.rcut_smth);
        let stats = dpa1_env_mat_stat(&frames, names, rcut, smooth, case.sel).unwrap();
        assert_eq!(stats.len(), case.dstd.len());
        for (t, (ours, theirs)) in stats.iter().zip(&case.dstd).enumerate() {
            assert_eq!(ours.mean, [0.0; 4]);
            for (a, (x, y)) in ours.std.iter().zip(theirs).enumerate() {
                assert!(
                    (x - y).abs() <= 1e-12,
                    "sel {}, dstd[{t}][{a}]: {x} vs {y}",
                    case.sel
                );
            }
        }
    }
}

#[test]
fn statistics_match_deepmd_reference() {
    let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("fixtures");
    let dataset = Dataset::load(root.join("stats-dataset.jsonl")).unwrap();
    let reference: Reference = serde_json::from_str(
        &std::fs::read_to_string(root.join("stats-deepmd-reference.json")).unwrap(),
    )
    .unwrap();
    let names = &dataset.header.type_map;
    let frames: Vec<&Frame> = dataset.frames.iter().map(|f| &f.frame).collect();
    let energies: Vec<f64> = dataset
        .frames
        .iter()
        .map(|f| f.labels.energy.unwrap())
        .collect();
    let close = |a: f64, b: f64| (a - b).abs() <= 1e-8 * b.abs().max(1.0);

    let neighbors = neighbor_stat(&frames, names, reference.rcut).unwrap();
    assert_eq!(neighbors.max_nbor_size, reference.max_nbor_size);
    assert!(close(neighbors.min_nbor_dist, reference.min_nbor_dist));

    let stats = env_mat_stat(
        &frames,
        names,
        reference.rcut,
        reference.rcut_smth,
        &reference.sel,
    )
    .unwrap();
    assert_eq!(stats.len(), reference.davg.len());
    for (t, normalization) in stats.iter().enumerate() {
        for a in 0..4 {
            assert!(
                close(normalization.mean[a], reference.davg[t][a]),
                "davg[{t}][{a}]: {} vs {}",
                normalization.mean[a],
                reference.davg[t][a]
            );
            assert!(
                close(normalization.std[a], reference.dstd[t][a]),
                "dstd[{t}][{a}]: {} vs {}",
                normalization.std[a],
                reference.dstd[t][a]
            );
        }
    }

    let fit = energy_bias(&frames, &energies, names).unwrap();
    for (ours, theirs) in fit.bias.iter().zip(&reference.energy_bias) {
        assert!(close(*ours, *theirs), "bias {ours} vs {theirs}");
    }
    assert!(close(fit.std, reference.energy_std));
}

#[derive(serde::Deserialize)]
struct HybridReference {
    parts: Vec<PartReference>,
}

/// A descriptor of the hybrid with DeePMD-kit's statistics for it, and the
/// statistics over what it reads in the forward pass of the hybrid.
#[derive(serde::Deserialize)]
struct PartReference {
    #[serde(rename = "type")]
    kind: String,
    rcut: f64,
    rcut_smth: f64,
    sel: Vec<usize>,
    davg: Vec<Vec<f64>>,
    dstd: Vec<Vec<f64>>,
    as_in_the_forward_pass: Readings,
}

#[derive(serde::Deserialize)]
struct Readings {
    davg: Vec<Vec<f64>>,
    dstd: Vec<Vec<f64>>,
}

/// DeePMD-kit gives every descriptor of a hybrid the statistics it has as
/// the descriptor of a model: over the neighbors it selects itself, within
/// its own cutoff and with its own slots. In the forward pass of the hybrid
/// the descriptor reads other neighbors where slots are short (the first
/// slots of each type of the list of all descriptors), and the statistics
/// over those are other numbers: the fixture has both, from DeePMD-kit.
/// What a trainer computes for a descriptor of a hybrid is the first.
///
/// The three-body descriptor has the four statistics of the angular one
/// (DeePMD-kit computes them with the same code); a model keeps the width of
/// its directions and nothing else of them.
#[test]
fn the_descriptors_of_a_hybrid_have_the_statistics_they_have_alone() {
    let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("fixtures");
    let dataset = Dataset::load(root.join("stats-dataset.jsonl")).unwrap();
    let reference: HybridReference = serde_json::from_str(
        &std::fs::read_to_string(root.join("hybrid-stats-deepmd-reference.json")).unwrap(),
    )
    .unwrap();
    let names = &dataset.header.type_map;
    let frames: Vec<&Frame> = dataset.frames.iter().map(|f| &f.frame).collect();
    let close = |a: f64, b: f64| (a - b).abs() <= 1e-8 * b.abs().max(1.0);
    let kinds: Vec<&str> = reference.parts.iter().map(|p| p.kind.as_str()).collect();
    assert_eq!(kinds, ["se_e2_a", "se_e2_r", "se_e3"]);
    for part in &reference.parts {
        let stats = env_mat_stat(&frames, names, part.rcut, part.rcut_smth, &part.sel).unwrap();
        assert_eq!(stats.len(), part.davg.len(), "{}", part.kind);
        // se_e2_r has the radial entry only; of se_e2_a and se_e3 all four.
        let entries = part.davg[0].len();
        assert_eq!(
            entries,
            if part.kind == "se_e2_r" { 1 } else { 4 },
            "{}",
            part.kind
        );
        // How far the statistics over what the descriptor reads in the
        // forward pass are from these, at most over the central types.
        let mut other_reading = 0.0_f64;
        for (t, normalization) in stats.iter().enumerate() {
            for a in 0..entries {
                assert!(
                    close(normalization.mean[a], part.davg[t][a]),
                    "{} davg[{t}][{a}]: {} vs {}",
                    part.kind,
                    normalization.mean[a],
                    part.davg[t][a]
                );
                assert!(
                    close(normalization.std[a], part.dstd[t][a]),
                    "{} dstd[{t}][{a}]: {} vs {}",
                    part.kind,
                    normalization.std[a],
                    part.dstd[t][a]
                );
                let forward = &part.as_in_the_forward_pass;
                other_reading = other_reading
                    .max((forward.davg[t][a] - part.davg[t][a]).abs())
                    .max((forward.dstd[t][a] - part.dstd[t][a]).abs());
            }
        }
        // The fixture tells the two apart: by 6e-5 for the mean of the
        // angular descriptor, 1e-6 for that of the radial one, and 3e-5 for
        // the width of the directions of the three-body one.
        assert!(
            other_reading > 5e-7,
            "{}: the readings differ by {other_reading} only",
            part.kind
        );
        if part.kind == "se_e3" {
            // In what the descriptor reads, the width of its directions.
            let forward = &part.as_in_the_forward_pass;
            let directions = (0..stats.len())
                .map(|t| (forward.dstd[t][1] - part.dstd[t][1]).abs())
                .fold(0.0, f64::max);
            assert!(directions > 1e-5, "{directions}");
        }
    }
}
