//! What the commands say of neighbors beyond `sel` on the CPU, whose backend
//! fails on such a frame: that none was dropped, not that it is not known.
//! `gpu_runtime.rs` has the runtime that drops them, `run_deviation.rs` the
//! members of a run and of `model-deviation`.
use serde_json::{json, Value};
use std::{path::Path, process::Command};

#[test]
fn on_the_cpu_no_neighbors_are_dropped() {
    let directory =
        std::env::temp_dir().join(format!("omnimd-dropped-neighbors-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&directory);
    std::fs::create_dir_all(&directory).unwrap();
    let model = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../native/fixtures/synthetic-v1.json")
        .canonicalize()
        .unwrap();
    let options = json!({"native_model": model});
    let frame = json!({
        "positions": [[0.2, 0.3, 0.4], [1.1, 0.5, 0.7], [0.6, 1.4, 0.9], [2.4, 2.0, 2.2]],
        "species": ["O", "H", "H", "O"],
        "cell": [[3.7, 0.0, 0.0], [1.2, 3.4, 0.0], [0.6, 0.5, 3.8]],
        "units": "EvAngstrom"
    });
    // Standard output of `check`, else the records written.
    let run = |command: &str, request: &Value, succeeds: bool| {
        let input = directory.join(format!("{command}.json"));
        let output = directory.join(format!("{command}.jsonl"));
        std::fs::write(&input, request.to_string()).unwrap();
        let mut program = Command::new(env!("CARGO_BIN_EXE_omnimd-mlmd"));
        program.arg(command).arg(&input);
        if command != "check" {
            program.arg(&output);
        }
        let run = program.output().unwrap();
        let notes = String::from_utf8(run.stderr).unwrap();
        assert_eq!(run.status.success(), succeeds, "{command}: {notes}");
        assert!(!notes.contains("dropped"), "{command}: {notes}");
        match command {
            "check" => String::from_utf8(run.stdout).unwrap(),
            _ => std::fs::read_to_string(output).unwrap(),
        }
    };
    let last =
        |text: &str| -> Value { serde_json::from_str(text.lines().last().unwrap()).unwrap() };

    let checked = run(
        "check",
        &json!({"options": options, "frame": frame, "masses": [15.999, 1.008, 1.008, 15.999],
            "initialize_velocities":
                {"temperature_kelvin": 300.0, "seed": 7, "rescale_to_temperature": true},
            "ensemble": {"kind": "nve"}, "timestep_fs": 0.5, "steps": 1, "sample_every": 1}),
        true,
    );
    assert!(checked.contains("no neighbors dropped"), "{checked}");

    let dataset = directory.join("frames.jsonl");
    let header = json!({"kind": "header", "header": {"schema": "omnimd-dataset-jsonl-v1",
        "type_map": ["O", "H"], "units": "EvAngstrom", "virial_convention": "MinusDEpsilonRow",
        "source": "test", "selected_sets": []}});
    let data = json!({"kind": "frame", "data": {"index": 0, "id": "water-0", "frame": frame,
        "labels": {"energy": null, "forces": null, "virial": null}}});
    let end = json!({"kind": "completed", "frames": 1, "source_sha256": {}});
    std::fs::write(&dataset, format!("{header}\n{data}\n{end}\n")).unwrap();
    let text = run(
        "batch-eval",
        &json!({"options": options, "dataset": dataset}),
        true,
    );
    assert!(!text.contains("neighbors_truncated"));
    assert_eq!(last(&text)["truncated_frames"], json!(0));

    // It stops at its first move, short of convergence.
    let text = run(
        "minimize",
        &json!({"options": options, "frame": frame, "minimization": {
            "force_tolerance_ev_per_angstrom": 1e-9, "energy_tolerance_ev": 1e-12,
            "initial_step_angstrom2_per_ev": 0.001, "max_displacement_angstrom": 0.01,
            "max_backtracks": 40, "max_iterations": 1, "armijo": 1e-4}}),
        false,
    );
    assert!(!text.contains("neighbors_truncated"));
    assert_eq!(last(&text)["truncated_iterations"], json!(0));
    std::fs::remove_dir_all(directory).unwrap();
}
