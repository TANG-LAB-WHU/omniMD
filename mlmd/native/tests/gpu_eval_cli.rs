//! `omnimd-native-gpu-eval` as a program: its evaluations against the CPU
//! reference, and the lines on standard error that the scripts of `bench/`
//! read. Skips without a CUDA device unless OMNIMD_REQUIRE_GPU is set; the
//! requests it refuses need none.
#![cfg(feature = "gpu")]
mod common;
use common::{frame, model_of_width};
use omnimd_ml_contract::{Evaluation, Frame, Potential};
use omnimd_native::{Model, NativePotential};
use serde_json::Value;
use std::path::{Path, PathBuf};
use std::process::{Command, Output};

const CUBE: [[f64; 3]; 3] = [[8.0, 0.0, 0.0], [0.0, 8.0, 0.0], [0.0, 0.0, 8.0]];

/// A directory of its own for a test, removed at the end of one that passes.
struct Workspace(PathBuf);

impl Workspace {
    fn new(name: &str) -> Self {
        let path = std::env::temp_dir().join(format!("omnimd-eval-{name}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&path);
        std::fs::create_dir_all(&path).unwrap();
        Self(path)
    }

    fn model(&self, name: &str, model: &Model) -> String {
        let path = self.0.join(name);
        std::fs::write(&path, serde_json::to_string(model).unwrap()).unwrap();
        path.to_str().unwrap().into()
    }

    /// Runs the program with `input` on its standard input, from a file: a
    /// pipe could fill up while the program waits to write.
    fn run(&self, input: &str, arguments: &[&str]) -> Output {
        let path = self.0.join("input.jsonl");
        std::fs::write(&path, input).unwrap();
        Command::new(env!("CARGO_BIN_EXE_omnimd-native-gpu-eval"))
            .args(arguments)
            .stdin(std::fs::File::open(&path).unwrap())
            .output()
            .unwrap()
    }

    /// The same for a run that must succeed: its lines on standard output
    /// and on standard error.
    fn lines(&self, input: &str, arguments: &[&str]) -> (Vec<Value>, Vec<String>) {
        let run = self.run(input, arguments);
        let notes = String::from_utf8(run.stderr).unwrap();
        assert!(run.status.success(), "{arguments:?}: {notes}");
        let out = String::from_utf8(run.stdout).unwrap();
        (
            out.lines()
                .map(|line| serde_json::from_str(line).unwrap())
                .collect(),
            notes.lines().map(String::from).collect(),
        )
    }

    fn done(self) {
        std::fs::remove_dir_all(self.0).unwrap();
    }
}

/// Three frames that differ in atoms, cell and size, and the input with them:
/// a frame a line, with a blank line after the first, so that the second and
/// the third are on lines 3 and 4.
fn frames() -> (Vec<Frame>, String) {
    let skewed = [[9.0, 0.0, 0.0], [1.5, 8.5, 0.0], [-1.0, 0.8, 9.2]];
    let frames = vec![
        frame(CUBE, 4, 2, true, 71),
        frame(skewed, 5, 2, true, 72),
        frame(CUBE, 3, 2, false, 73),
    ];
    let text: Vec<String> = frames
        .iter()
        .map(|frame| serde_json::to_string(frame).unwrap())
        .collect();
    (frames, format!("{}\n\n{}\n{}\n", text[0], text[1], text[2]))
}

/// More outputs than a warp has lanes, and slots for every neighbor of
/// [`frames`]. Different seeds give models of one architecture.
fn wide_model(seed: u64) -> Model {
    model_of_width(2, vec![80, 160], 4.5, seed, 40, 4)
}

fn on_cpu(model: &Model, frames: &[Frame]) -> Vec<Evaluation> {
    let mut cpu = NativePotential::new(model.clone()).unwrap();
    frames
        .iter()
        .map(|frame| cpu.eval(frame).unwrap())
        .collect()
}

/// Difference of the energies per atom, and the largest of the forces and of
/// the virial, each over its largest expected component.
fn apart(got: &Evaluation, expected: &Evaluation) -> (f64, f64) {
    let natoms = expected.forces.len();
    got.validate(natoms).unwrap();
    let relative = |got: &mut dyn Iterator<Item = &f64>, expected: Vec<f64>| {
        let scale = expected.iter().fold(1e-3_f64, |most, v| most.max(v.abs()));
        let gap = got
            .zip(&expected)
            .fold(0.0_f64, |most, (a, b)| most.max((a - b).abs()));
        gap / scale
    };
    let forces = expected.forces.iter().flatten().copied().collect();
    let virial = expected.virial.iter().flatten().copied().collect();
    let forces = relative(&mut got.forces.iter().flatten(), forces);
    let virial = relative(&mut got.virial.iter().flatten(), virial);
    let energy = (got.energy - expected.energy).abs() / natoms as f64;
    (energy, forces.max(virial))
}

/// An output line as an evaluation: it has the fields of one and no other.
fn evaluation(line: &Value) -> Evaluation {
    serde_json::from_value(line.clone()).unwrap()
}

/// The JSON lines of standard error that have `key`.
fn records(notes: &[String], key: &str) -> Vec<Value> {
    notes
        .iter()
        .filter(|line| line.starts_with('{'))
        .map(|line| serde_json::from_str::<Value>(line).unwrap())
        .filter(|record| record.get(key).is_some())
        .collect()
}

#[test]
fn every_way_through_the_program_gives_the_evaluations_of_the_cpu() {
    if !omnimd_gpu::testing::device_or_skip() {
        return;
    }
    let work = Workspace::new("ways");
    let (frames, input) = frames();
    let model = wide_model(61);
    let path = work.model("model.json", &model);
    let expected = on_cpu(&model, &frames);
    const FLOAT64: (f64, f64) = (1e-12, 1e-10);
    let ways: [(&[&str], (f64, f64)); 7] = [
        (&[], FLOAT64),
        (&["--batch", "2"], FLOAT64),
        (&["--batch", "8", "--chunk", "50"], FLOAT64),
        // Sums on the device are for more atoms than these frames have. The
        // program does not say whether cuBLAS ran the fitting nets.
        (&["--device-sums", "0", "--bench", "1"], FLOAT64),
        (&["--fused-fitting", "0"], FLOAT64),
        (&["--compress", "0.8"], (1e-10, 1e-8)),
        (&["--precision", "float32"], (1e-6, 1e-4)),
    ];
    for (way, (energy, rest)) in ways {
        let arguments = [&[path.as_str()][..], way].concat();
        let (out, notes) = work.lines(&input, &arguments);
        assert_eq!(out.len(), frames.len(), "{way:?}");
        for (index, (line, expected)) in out.iter().zip(&expected).enumerate() {
            let gap = apart(&evaluation(line), expected);
            assert!(
                gap.0 <= energy && gap.1 <= rest,
                "{way:?}, frame {index}: {gap:?}"
            );
        }
        // What the program says of itself.
        let header = |start: &str| notes.iter().find(|line| line.starts_with(start));
        assert!(header("device: ").is_some(), "{way:?}: {notes:?}");
        let precision = header("precision: ").unwrap();
        let network = match way.contains(&"float32") {
            true => "network f32",
            false => "network f64",
        };
        let compressed = way.contains(&"--compress");
        assert!(precision.contains(network), "{way:?}: {precision}");
        assert_eq!(precision.contains("embedding exact"), !compressed);
        assert_eq!(header("tables: ").is_some(), compressed);
        assert_eq!(precision.contains("chunk 50 atoms"), way.contains(&"50"));
        let timed = records(&notes, "sums_on_device");
        assert_eq!(timed.len(), if way.contains(&"--bench") { 3 } else { 0 });
        assert!(timed.iter().all(|timing| timing["sums_on_device"] == true));
        for unwanted in ["warning", "note"] {
            assert!(header(unwanted).is_none(), "{way:?}: {notes:?}");
        }
    }
    work.done();
}

#[test]
fn members_are_evaluated_together_an_array_a_frame() {
    if !omnimd_gpu::testing::device_or_skip() {
        return;
    }
    let work = Workspace::new("members");
    let (frames, input) = frames();
    let models = [wide_model(61), wide_model(62), wide_model(63)];
    let paths: Vec<String> = models
        .iter()
        .enumerate()
        .map(|(index, model)| work.model(&format!("model-{index}.json"), model))
        .collect();
    let expected: Vec<Vec<Evaluation>> =
        models.iter().map(|model| on_cpu(model, &frames)).collect();
    // The members differ by more than the comparison allows.
    assert!(apart(&expected[1][0], &expected[0][0]).1 > 1e-3);
    for batch in ["1", "2"] {
        let (out, notes) = work.lines(
            &input,
            &[
                &paths[0], "--member", &paths[1], "--batch", batch, "--member", &paths[2],
            ],
        );
        assert_eq!(out.len(), frames.len());
        for (index, line) in out.iter().enumerate() {
            let members = line.as_array().unwrap();
            assert_eq!(members.len(), models.len());
            for (member, of_member) in members.iter().zip(&expected) {
                let gap = apart(&evaluation(member), &of_member[index]);
                assert!(gap.0 <= 1e-12 && gap.1 <= 1e-10, "frame {index}: {gap:?}");
            }
        }
        let batches = format!("3 models, batches of {batch} frames");
        assert!(notes.iter().any(|line| line.contains(&batches)));
    }
    work.done();
}

#[test]
fn timings_leave_the_evaluations_alone() {
    if !omnimd_gpu::testing::device_or_skip() {
        return;
    }
    let work = Workspace::new("bench");
    let (frames, input) = frames();
    let model = wide_model(61);
    let path = work.model("model.json", &model);
    let expected = on_cpu(&model, &frames);
    let atoms: Vec<usize> = frames.iter().map(|frame| frame.positions.len()).collect();
    let positive = |value: &Value| value.as_f64().is_some_and(|v| v > 0.0 && v.is_finite());

    // A frame at a time: a timing, the stages and the check pass of each.
    let (out, notes) = work.lines(&input, &[&path, "--bench", "3", "--profile"]);
    assert_eq!(out.len(), frames.len());
    for (line, expected) in out.iter().zip(&expected) {
        let gap = apart(&evaluation(line), expected);
        assert!(gap.0 <= 1e-12 && gap.1 <= 1e-10, "{gap:?}");
    }
    let timings = records(&notes, "ms_per_eval");
    let stages = records(&notes, "stages_ms");
    let checks = records(&notes, "check_pass");
    assert_eq!((timings.len(), stages.len(), checks.len()), (3, 3, 3));
    for (index, line) in [1, 3, 4].into_iter().enumerate() {
        let timing = &timings[index];
        assert_eq!(
            (&timing["frame"], &timing["natoms"]),
            (&line.into(), &atoms[index].into())
        );
        assert_eq!(timing["evaluations"], 3);
        assert_eq!(timing["precision"], "f64");
        assert_eq!(timing["table_fallbacks"], 0);
        assert_eq!(timing["sums_on_device"], false);
        assert!(positive(&timing["ms_per_eval"]), "{timing}");
        // Only a batch or a committee has a time for each of its parts.
        assert!(timing.get("ms_per_frame_and_model").is_none());
        assert_eq!(stages[index]["frame"], line);
        assert_eq!(stages[index]["evaluations"], 3);
        let times = stages[index]["stages_ms"].as_object().unwrap();
        assert!(times["chunks"].as_u64().unwrap() >= 1, "{times:?}");
        let check = &checks[index]["check_pass"];
        assert_eq!(
            (&check["frame"], &check["in_place"], &check["finite"]),
            (&line.into(), &true.into(), &true.into())
        );
        for difference in ["forces_max_abs_diff", "virials_max_abs_diff"] {
            assert!(check[difference].as_f64().unwrap() <= 1e-10, "{check}");
        }
    }

    // Batches: one timing a batch, with the frame that starts it.
    let (out, notes) = work.lines(&input, &[&path, "--batch", "2", "--bench", "3"]);
    assert_eq!(out.len(), frames.len());
    let timings = records(&notes, "ms_per_eval");
    assert_eq!(timings.len(), 2);
    for (timing, (line, count, natoms)) in timings
        .iter()
        .zip([(1, 2, atoms[0] + atoms[1]), (4, 1, atoms[2])])
    {
        assert_eq!(
            (&timing["frame"], &timing["frames"], &timing["natoms"]),
            (&line.into(), &count.into(), &natoms.into())
        );
        assert_eq!(timing["models"], 1);
        let share = timing["ms_per_eval"].as_f64().unwrap() / timing["frames"].as_f64().unwrap();
        let given = timing["ms_per_frame_and_model"].as_f64().unwrap();
        assert!((given - share).abs() <= 1e-12 * share, "{timing}");
    }

    // Batch sizes in one process: timings only.
    let (out, notes) = work.lines(&input, &[&path, "--bench", "1", "--bench-batches", "1,3"]);
    assert!(out.is_empty());
    let timings = records(&notes, "ms_per_eval");
    assert_eq!(timings.len(), 2);
    for (timing, count) in timings.iter().zip([1, 3]) {
        assert_eq!(
            (&timing["frames"], &timing["natoms"]),
            (&count.into(), &atoms[..count].iter().sum::<usize>().into())
        );
        assert_eq!(timing["evaluations"], 20);
        assert!(positive(&timing["ms_per_eval"]), "{timing}");
    }
    work.done();
}

/// Two frames with neighbors on lines 2 and 4, before, between and after them
/// one without, and a blank line; and the frames.
fn sparse_and_dense() -> (Vec<Frame>, String) {
    let mut dense = frame(CUBE, 4, 2, true, 74);
    // One pair at half an angstrom.
    dense.positions[1] = dense.positions[0];
    dense.positions[1][0] += 0.5;
    // Two atoms out of each other's reach.
    let mut sparse = frame(CUBE, 2, 2, false, 75);
    sparse.positions.truncate(2);
    sparse.species.truncate(2);
    sparse.positions[1] = [30.0, 30.0, 30.0];
    let text = |frame: &Frame| serde_json::to_string(frame).unwrap();
    let input = format!(
        "{}\n{}\n\n{}\n{}\n",
        text(&sparse),
        text(&dense),
        text(&dense),
        text(&sparse)
    );
    (vec![sparse.clone(), dense.clone(), dense, sparse], input)
}

/// Frames with atoms closer than the tables reach are evaluated with the
/// exact networks, and the program says so for whichever batch they are in.
#[test]
fn frames_outside_the_tables_are_noted() {
    if !omnimd_gpu::testing::device_or_skip() {
        return;
    }
    let work = Workspace::new("range");
    let (frames, input) = sparse_and_dense();
    let model = wide_model(61);
    let path = work.model("model.json", &model);
    let expected = on_cpu(&model, &frames);
    // Tables reach down to a fifth of what they are asked for: 0.7 Å.
    let one = |line: usize| format!("frame {line}");
    for (batch, which) in [
        ("1", vec![one(2), one(4)]),
        (
            "2",
            vec![
                "1 of the 2 frames from frame 1 on".into(),
                "1 of the 2 frames from frame 4 on".into(),
            ],
        ),
        ("4", vec!["2 of the 4 frames from frame 1 on".into()]),
    ] {
        let (out, notes) = work.lines(&input, &[&path, "--compress", "3.5", "--batch", batch]);
        assert_eq!(out.len(), frames.len());
        for (line, expected) in out.iter().zip(&expected) {
            let gap = apart(&evaluation(line), expected);
            assert!(gap.0 <= 1e-12 && gap.1 <= 1e-10, "{gap:?}");
        }
        let said: Vec<&String> = notes.iter().filter(|l| l.starts_with("note")).collect();
        let wanted: Vec<String> = which
            .iter()
            .map(|which: &String| {
                format!(
                    "note: {which} left the embedding table range; the exact networks were used"
                )
            })
            .collect();
        assert_eq!(
            said,
            wanted.iter().collect::<Vec<_>>(),
            "batches of {batch}"
        );
    }
    work.done();
}

/// A frame with more neighbors than the model has slots is evaluated with the
/// nearest, and the program names it, whichever frame of a batch it is.
#[test]
fn frames_with_more_neighbors_than_sel_are_named() {
    if !omnimd_gpu::testing::device_or_skip() {
        return;
    }
    let work = Workspace::new("sel");
    // Room for 4 and 6 neighbors: fewer than are within the cutoff.
    let path = work.model("model.json", &model_of_width(2, vec![4, 6], 4.0, 64, 40, 4));
    let (_, input) = sparse_and_dense();
    for batch in ["1", "3", "4"] {
        let (out, notes) = work.lines(&input, &[&path, "--batch", batch]);
        assert_eq!(out.len(), 4);
        let named: Vec<&String> = notes.iter().filter(|l| l.starts_with("warning")).collect();
        let warning = |line: usize| {
            format!("warning: frame {line} has more neighbors than sel; nearest kept")
        };
        assert_eq!(named, [&warning(2), &warning(4)], "batches of {batch}");
    }
    work.done();
}

/// A dpa1 file, whose shared nets the program folds. The one here has fewer
/// slots than the frames of its reference have neighbors: DeePMD-kit's
/// numbers are those of the nearest, and the program names the frames.
#[test]
fn a_dpa1_file_and_its_frames_with_more_neighbors_than_sel() {
    if !omnimd_gpu::testing::device_or_skip() {
        return;
    }
    let work = Workspace::new("dpa1");
    let fixtures = Path::new(env!("CARGO_MANIFEST_DIR")).join("fixtures");
    let path = fixtures.join("dpa1-tight-model.native.json");
    let path = path.to_str().unwrap();
    let text = std::fs::read_to_string(fixtures.join("dpa1-deepmd-reference.json")).unwrap();
    let reference: Value = serde_json::from_str(&text).unwrap();
    let cases: Vec<&Value> = reference["cases"]
        .as_array()
        .unwrap()
        .iter()
        .filter(|case| case["model"] == "dpa1-tight-model.native.json")
        .collect();
    assert_eq!(cases.len(), 2);
    // Between the two a frame with fewer atoms than the model has slots.
    let mut few: Frame = serde_json::from_value(cases[1]["frame"].clone()).unwrap();
    few.positions.truncate(8);
    few.species.truncate(8);
    let few_line = serde_json::to_string(&few).unwrap();
    let input = format!("{}\n{few_line}\n{}\n", cases[0]["frame"], cases[1]["frame"]);
    let model = NativePotential::load(path).unwrap().model().clone();
    let of_few = on_cpu(&model, &[few]).remove(0);
    let of_case = |case: &Value| Evaluation {
        energy: case["energy"].as_f64().unwrap(),
        forces: serde_json::from_value(case["forces"].clone()).unwrap(),
        virial: serde_json::from_value(case["virial"].clone()).unwrap(),
        units: of_few.units,
    };
    let expected = [of_case(cases[0]), of_few.clone(), of_case(cases[1])];
    for batch in ["1", "3"] {
        let (out, notes) = work.lines(&input, &[path, "--batch", batch]);
        assert_eq!(out.len(), 3);
        for (line, expected) in out.iter().zip(&expected) {
            let (energy, others) = apart(&evaluation(line), expected);
            assert!(
                energy < 1e-12 && others < 1e-10,
                "batches of {batch}: {energy} {others}"
            );
        }
        let named: Vec<&String> = notes.iter().filter(|l| l.starts_with("warning")).collect();
        let warning = |line: usize| {
            format!("warning: frame {line} has more neighbors than sel; nearest kept")
        };
        assert_eq!(named, [&warning(1), &warning(3)], "batches of {batch}");
    }
    work.done();
}

/// A frame that is none ends the program with its line; the evaluations of
/// the batches before it are written.
#[test]
fn a_broken_frame_ends_the_run_and_is_named() {
    if !omnimd_gpu::testing::device_or_skip() {
        return;
    }
    let work = Workspace::new("broken");
    let (_, input) = frames();
    let path = work.model("model.json", &wide_model(61));
    let good = input.lines().next().unwrap();
    let run = work.run(&format!("{good}\n\n{{\"positions\": 1}}\n"), &[&path]);
    let notes = String::from_utf8(run.stderr).unwrap();
    assert_eq!(run.status.code(), Some(1), "{notes}");
    assert!(
        notes.contains("GPU evaluation stopped: frame 3: "),
        "{notes}"
    );
    assert_eq!(String::from_utf8(run.stdout).unwrap().lines().count(), 1);
    work.done();
}

/// What the program refuses before it looks for a device.
#[test]
fn requests_that_make_no_sense_are_refused() {
    let work = Workspace::new("refused");
    let path = work.model("model.json", &wide_model(61));
    let missing = work.0.join("missing.json");
    let missing = missing.to_str().unwrap();
    let cases: [(&[&str], &str); 13] = [
        (&[], "usage: "),
        (&[&path, "--unknown"], "usage: "),
        (&[&path, "--chunk"], "usage: "),
        (&[&path, "--precision", "float16"], "unknown precision"),
        (&[&path, "--bench", "often"], "invalid digit"),
        (&[&path, "--batch", "0"], "at least one frame"),
        (
            &[&path, "--bench", "1", "--bench-batches", "2,0"],
            "at least one frame",
        ),
        (&[&path, "--bench-batches", "2"], "needs --bench"),
        (&[&path, "--grouped-fitting", "yes"], "takes on or off"),
        (&[&path, "--inline-tables", "yes"], "takes on or off"),
        (&[&path, "--tiled-fitting", "yes"], "takes on or off"),
        (&[missing], "read native model"),
        (&[&path, "--member", missing], "read native model"),
    ];
    for (arguments, reason) in cases {
        let run = work.run("", arguments);
        let notes = String::from_utf8(run.stderr).unwrap();
        assert_eq!(run.status.code(), Some(1), "{arguments:?}: {notes}");
        assert!(
            notes.starts_with("GPU evaluation stopped: ") && notes.contains(reason),
            "{arguments:?}: {notes}"
        );
        assert!(run.stdout.is_empty());
    }
    assert!(Path::new(&path).is_file());
    work.done();
}
