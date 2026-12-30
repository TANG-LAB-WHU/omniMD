//! A dpa1 model behind the engine CLI. The CPU evaluator refuses a frame in
//! which an atom has more neighbors than the model has slots; the GPU
//! runtime keeps the nearest and says so.
use serde_json::{json, Value};
use std::{
    path::{Path, PathBuf},
    process::{Command, Output},
};

fn fixture(name: &str) -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../native/fixtures")
        .join(name)
        .canonicalize()
        .unwrap()
}

fn work_directory(name: &str) -> PathBuf {
    let directory = std::env::temp_dir().join(format!("omnimd-dpa1-{name}-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&directory);
    std::fs::create_dir_all(&directory).unwrap();
    directory
}

/// Runs a command that writes a file, whether it succeeds or not.
fn attempt(command: &str, directory: &Path, name: &str, request: &Value) -> (Output, PathBuf) {
    let input = directory.join(format!("{name}.json"));
    let output = directory.join(format!("{name}.jsonl"));
    std::fs::write(&input, request.to_string()).unwrap();
    let run = Command::new(env!("CARGO_BIN_EXE_omnimd-mlmd"))
        .arg(command)
        .arg(&input)
        .arg(&output)
        .output()
        .unwrap();
    (run, output)
}

/// The records of a command that succeeds, and what it said.
fn engine(command: &str, directory: &Path, name: &str, request: &Value) -> (Vec<Value>, String) {
    let (run, output) = attempt(command, directory, name, request);
    let notes = String::from_utf8(run.stderr).unwrap();
    assert!(run.status.success(), "{name}: {notes}");
    let records = std::fs::read_to_string(output)
        .unwrap()
        .lines()
        .map(|line| serde_json::from_str(line).unwrap())
        .collect();
    (records, notes)
}

/// The frame with a cell that DeePMD-kit evaluated with the model of
/// `file`, and the energy it gives.
fn reference(file: &str) -> (Value, f64) {
    let text = std::fs::read_to_string(fixture("dpa1-deepmd-reference.json")).unwrap();
    let reference: Value = serde_json::from_str(&text).unwrap();
    let case = reference["cases"]
        .as_array()
        .unwrap()
        .iter()
        .find(|case| case["model"] == file && case["frame"]["cell"].is_array())
        .unwrap();
    (case["frame"].clone(), case["energy"].as_f64().unwrap())
}

/// Four types, and slots for more neighbors than an atom has in the frame.
const MODEL: &str = "dpa1-doubling-model.native.json";
/// Nine slots, against 21 to 24 neighbors.
const TIGHT: &str = "dpa1-tight-model.native.json";

/// A run of 30 fs from the frame of the reference.
fn nve(options: Value, frame: &Value, timestep_fs: f64) -> Value {
    let steps = (30.0 / timestep_fs).round() as u64;
    let masses: Vec<f64> = frame["species"]
        .as_array()
        .unwrap()
        .iter()
        .map(|name| match name.as_str().unwrap() {
            "O" => 15.999,
            "H" => 1.008,
            "Ca" => 40.078,
            "P" => 30.974,
            other => panic!("{other}"),
        })
        .collect();
    json!({
        "options": options,
        "masses": masses,
        "frame": frame,
        "initialize_velocities":
            {"temperature_kelvin": 300.0, "seed": 11, "rescale_to_temperature": true},
        "remove_center_of_mass": true,
        "ensemble": {"kind": "nve"},
        "timestep_fs": timestep_fs,
        "steps": steps,
        "sample_every": steps / 3
    })
}

fn samples(records: &[Value]) -> Vec<&Value> {
    records.iter().filter(|r| r["kind"] == "frame").collect()
}

#[test]
fn nve_with_a_dpa1_model_conserves_its_energy() {
    let directory = work_directory("nve");
    let (frame, energy) = reference(MODEL);
    let options = json!({"native_model": fixture(MODEL)});
    let run = |name: &str, timestep_fs: f64| {
        let request = nve(options.clone(), &frame, timestep_fs);
        engine("run", &directory, name, &request).0
    };
    let records = run("whole", 0.5);
    assert_eq!(records[0]["metadata"]["backend"], "native-dpa1-v1");
    let frames = samples(&records);
    assert_eq!(frames.len(), 4, "steps 0, 20, 40 and 60");
    // The first frame is the reference frame: DeePMD-kit's energy for it.
    let first = frames[0]["evaluation"]["energy"].as_f64().unwrap();
    assert!((first - energy).abs() < 1e-11, "{first} against {energy}");
    let place = |frame: &Value| frame["frame"]["positions"][0][0].as_f64().unwrap();
    assert!((place(frames[3]) - place(frames[0])).abs() > 1e-4);
    // Half the step, a quarter of the error of the total energy.
    let drift = |records: &[Value]| {
        let completed = records.last().unwrap();
        assert_eq!(completed["kind"], "completed");
        completed["max_absolute_energy_drift_ev"].as_f64().unwrap()
    };
    let (coarse, fine) = (drift(&records), drift(&run("half", 0.25)));
    assert!(coarse < 1e-3, "drift {coarse} eV over 30 fs");
    assert!(
        (3.0..5.0).contains(&(coarse / fine)),
        "drift {coarse} eV at 0.5 fs and {fine} eV at 0.25 fs"
    );
    std::fs::remove_dir_all(directory).unwrap();
}

#[test]
fn the_cpu_refuses_more_neighbors_than_slots() {
    let directory = work_directory("refused");
    let (frame, _) = reference(TIGHT);
    let request = nve(json!({"native_model": fixture(TIGHT)}), &frame, 0.5);
    let (run, _) = attempt("run", &directory, "tight", &request);
    let notes = String::from_utf8(run.stderr).unwrap();
    assert!(!run.status.success());
    assert!(
        notes.contains("more than sel=9. The CPU evaluator refuses such a frame"),
        "{notes}"
    );
    std::fs::remove_dir_all(directory).unwrap();
}

#[cfg(feature = "native-gpu")]
fn on_gpu(file: &str) -> Value {
    json!({"native_model": fixture(file), "device": "cuda:0", "gpu_runtime": {}})
}

/// The same run on the GPU runtime follows the CPU trajectory.
#[cfg(feature = "native-gpu")]
#[test]
fn nve_with_a_dpa1_model_on_the_gpu_runtime_follows_the_cpu() {
    if !omnimd_native::gpu_testing::device_or_skip() {
        return;
    }
    let directory = work_directory("gpu");
    let (frame, _) = reference(MODEL);
    let on_cpu = nve(json!({"native_model": fixture(MODEL)}), &frame, 0.5);
    let (cpu, _) = engine("run", &directory, "cpu", &on_cpu);
    let (gpu, notes) = engine("run", &directory, "gpu", &nve(on_gpu(MODEL), &frame, 0.5));
    assert_eq!(gpu[0]["metadata"]["backend"], "native-gpu-dpa1");
    assert!(!notes.contains("dropped neighbors"), "{notes}");
    assert_eq!(gpu.last().unwrap()["truncated_evaluations"], 0);
    let (cpu, gpu) = (samples(&cpu), samples(&gpu));
    assert_eq!((cpu.len(), gpu.len()), (4, 4));
    let near = |ours: &Value, theirs: &Value, what: &str| {
        let (ours, theirs) = (ours.as_f64().unwrap(), theirs.as_f64().unwrap());
        assert!((ours - theirs).abs() < 1e-10, "{what}: {ours} and {theirs}");
    };
    for (ours, theirs) in gpu.iter().zip(&cpu) {
        let step = &theirs["step"];
        near(
            &ours["evaluation"]["energy"],
            &theirs["evaluation"]["energy"],
            &format!("step {step}, potential energy"),
        );
        near(
            &ours["total_energy_ev"],
            &theirs["total_energy_ev"],
            &format!("step {step}, total energy"),
        );
        for atom in 0..27 {
            for axis in 0..3 {
                near(
                    &ours["frame"]["positions"][atom][axis],
                    &theirs["frame"]["positions"][atom][axis],
                    &format!("step {step}, atom {atom}, axis {axis}"),
                );
            }
        }
    }
    std::fs::remove_dir_all(directory).unwrap();
}

/// What the CPU refuses the GPU runtime evaluates, with DeePMD-kit's energy,
/// and `run`, `check` and `batch-eval` say that neighbors were dropped.
#[cfg(feature = "native-gpu")]
#[test]
fn the_gpu_runtime_says_when_neighbors_are_dropped() {
    if !omnimd_native::gpu_testing::device_or_skip() {
        return;
    }
    let directory = work_directory("dropped");
    let (frame, energy) = reference(TIGHT);
    let request = nve(on_gpu(TIGHT), &frame, 0.5);
    let warnings = |notes: &str| notes.matches("dropped neighbors beyond its sel").count();
    let is_reference = |evaluation: &Value| {
        let got = evaluation["energy"].as_f64().unwrap();
        assert!((got - energy).abs() < 1e-10, "{got} against {energy}");
    };

    let (records, notes) = engine("run", &directory, "run", &request);
    assert_eq!(warnings(&notes), 1, "{notes}");
    let frames = samples(&records);
    assert_eq!(frames.len(), 4);
    assert!(frames.iter().all(|f| f["neighbors_truncated"] == true));
    is_reference(&frames[0]["evaluation"]);
    // The start and 60 steps.
    assert_eq!(records.last().unwrap()["truncated_evaluations"], 61);

    let input = directory.join("check.json");
    std::fs::write(&input, request.to_string()).unwrap();
    let run = Command::new(env!("CARGO_BIN_EXE_omnimd-mlmd"))
        .arg("check")
        .arg(&input)
        .output()
        .unwrap();
    let said = String::from_utf8(run.stdout).unwrap();
    assert!(run.status.success(), "{said}");
    assert!(said.contains("neighbors beyond sel dropped"), "{said}");

    // The frame between two with fewer atoms than the model has slots.
    let mut few = frame.clone();
    few["cell"] = Value::Null;
    for key in ["positions", "species"] {
        few[key].as_array_mut().unwrap().truncate(8);
    }
    let dataset = directory.join("frames.jsonl");
    let mut text = format!(
        "{}\n",
        json!({"kind": "header", "header": {"schema": "omnimd-dataset-jsonl-v1",
            "type_map": ["O", "H", "Ca"], "units": "EvAngstrom",
            "virial_convention": "MinusDEpsilonRow", "source": "dpa1 test",
            "selected_sets": []}})
    );
    for (index, frame) in [&few, &frame, &few].into_iter().enumerate() {
        let atoms = frame["positions"].as_array().unwrap().len();
        let labels = json!({"energy": 0.0, "forces": vec![[0.0; 3]; atoms], "virial": null});
        let data = json!({"index": index, "id": format!("frame-{index}"), "frame": frame,
            "labels": labels});
        text += &format!("{}\n", json!({"kind": "frame", "data": data}));
    }
    let end = json!({"kind": "completed", "frames": 3, "source_sha256": {}});
    text += &format!("{end}\n");
    std::fs::write(&dataset, text).unwrap();
    let request = json!({"options": on_gpu(TIGHT), "dataset": dataset});
    let (records, notes) = engine("batch-eval", &directory, "batch", &request);
    let predictions: Vec<&Value> = records
        .iter()
        .filter(|record| record["kind"] == "prediction")
        .collect();
    let marked: Vec<bool> = predictions
        .iter()
        .map(|record| record.get("neighbors_truncated") == Some(&json!(true)))
        .collect();
    assert_eq!(marked, [false, true, false]);
    is_reference(&predictions[1]["evaluation"]);
    assert_eq!(records.last().unwrap()["truncated_frames"], 1);
    assert_eq!(warnings(&notes), 1, "{notes}");
    std::fs::remove_dir_all(directory).unwrap();
}
