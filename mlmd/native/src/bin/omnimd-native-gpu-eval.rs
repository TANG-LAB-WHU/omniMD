//! JSONL evaluator on the omnimd-gpu runtime (device 0).
//!
//! ```text
//! omnimd-native-gpu-eval MODEL.json [--precision float64|float32] [--bench K]
//!                        [--profile] [--chunk ATOMS] [--compress RMIN[:STEP]]
//!                        [--member MODEL.json]... [--batch FRAMES] < frames.jsonl
//! ```
//!
//! `--precision float32` runs the networks, the stored environment rows, the
//! descriptor and their adjoints in float32 (geometry and the sums that give
//! forces and virial stay float64). `--bench K` times K in-process
//! evaluations of each frame after one warmup and prints one JSON line per
//! frame to stderr; `--profile` adds the times of the stages, means over as
//! many further evaluations: the host's time to issue each stage and the
//! device's time over it, between marks in its stream (see `StageTimes`).
//! `--chunk` overrides the per-chunk atom count.
//! `--compress RMIN` replaces the embedding nets by tables in pieces of
//! uneven length, each within a tolerance of its net (that of a table with
//! a knot every 0.01 on a smooth net, or of another step if `:STEP` is
//! given). RMIN is a distance in Å below the shortest expected: the tables
//! reach to a fifth of it, frames with closer pairs fall back to the exact
//! networks, and the size of the tables is printed. `--fused-fitting ROWS`
//! sets the most rows (atoms of a chunk times models) whose fitting nets run
//! in the single fused kernel instead of cuBLAS (0 disables it); the default
//! suits an RTX 4090. `--grouped-fitting on|off` has the cuBLAS path take
//! all nets in grouped products, or one net at a time, always instead of by
//! the default rule (which goes by the nets and rows of a chunk).
//! `--tiled-fitting on|off` has the fused fitting kernel take its first
//! layer in tiles always or never instead of by its size (on in float32 from
//! 65,536 weights); `on` fails for a model whose fitting nets do not suit
//! tiles. `--wide-forces CENTERS` sets the most centers (atoms of a chunk
//! times models) of a pass whose two-body force kernel gets its wider blocks
//! (0: none). `--block-sums CENTERS` sets, for every descriptor, the most
//! centers of a pass whose force kernel forms the sums of a block across its
//! warps in shared memory where the block has room (0: every warp reduces
//! its own, as before 2026-11-19). Each sets only its own half of the way:
//! where the driver says what the device keeps at once, the other half is
//! still chosen by it among the ways the flag leaves (at 300 centers of the
//! HAP se_e2_a model with tables, `--wide-forces 1000000` alone gives wide
//! blocks without the sums, and so does `--block-sums 0` alone, where
//! neither gives narrow blocks with the sums), so give both (0 or 1000000
//! each) to force one way. Without either, the two-body kernels take the
//! first of four ways whose blocks the device keeps all at once: wide blocks
//! with the sums, narrow ones with them, wide ones without, narrow ones
//! without (the header prints how many it keeps of each); past every way
//! the narrow blocks, with the sums for se_e2_r only. se_e3 forms the sums
//! in every pass. The bench lines give the way of the last two-body pass
//! (`force_threads`, `force_sums`). `--inline-tables on|off`
//! has the descriptor and force kernels of se_e2_a look the embedding
//! values up in the tables themselves (on), or read what a kernel of the
//! tables stored for every row (off), instead of by the precision (on in
//! float32, off in float64). `--device-sums CENTERS` sets the fewest centers
//! (atoms of a pass times models) whose sums of every frame the device forms
//! instead of the host (0: every pass); the bench lines say where the last
//! pass had them formed (`sums_on_device`). `--device-pack ATOMS` sets the
//! fewest atoms of a frame of one periodic system whose neighbor search
//! input the device packs instead of the host (0: every such frame); the
//! bench, profile and check-pass lines count the searches launched so far
//! and those the device packed (`searches`, `device_packs`).
//!
//! `--member` adds a model of the same architecture: the models are then
//! evaluated together as a committee, and each output line is the array of
//! their evaluations of a frame instead of one evaluation. `--batch FRAMES`
//! evaluates that many frames in one device pass (the last batch may be
//! smaller); the output is the same, and `--bench` and `--profile` then time
//! batches and report the first frame of each. `--bench-batches N,N,...`
//! (with `--bench K`) instead reads all frames and times passes over the
//! first N of them for each N in turn, about K evaluations of a frame by a
//! model each; it writes no evaluations.
use omnimd_gpu::{Device, Scalar};
use omnimd_ml_contract::{Evaluation, Frame};
use omnimd_native::{
    gpu_model::{GpuPotential, StageTimes},
    Model, NativePotential,
};
use std::io::{BufRead, Write};
use std::sync::Arc;
use std::time::Instant;

const USAGE: &str = "usage: omnimd-native-gpu-eval MODEL.json [--precision float64|float32] \
                     [--bench K] [--profile] [--chunk ATOMS] [--compress RMIN[:STEP]] \
                     [--fused-fitting ROWS] [--grouped-fitting on|off] [--tiled-fitting on|off] [--wide-forces CENTERS] \
                     [--block-sums CENTERS] [--inline-tables on|off] [--device-sums CENTERS] [--device-pack ATOMS] \
                     [--member MODEL.json]... [--batch FRAMES] [--bench-batches N,N,...] < frames.jsonl";

struct Options {
    model: String,
    members: Vec<String>,
    batch: usize,
    bench_batches: Vec<usize>,
    float32: bool,
    bench: usize,
    profile: bool,
    chunk: Option<usize>,
    compress: Option<(f64, f64)>,
    fused_fitting: Option<usize>,
    grouped_fitting: Option<bool>,
    tiled_fitting: Option<bool>,
    wide_forces: Option<usize>,
    block_sums: Option<usize>,
    inline_tables: Option<bool>,
    device_sums: Option<usize>,
    device_pack: Option<usize>,
}

fn options() -> Result<Options, Box<dyn std::error::Error>> {
    let mut args = std::env::args().skip(1);
    let mut options = Options {
        model: args.next().ok_or(USAGE)?,
        members: Vec::new(),
        batch: 1,
        bench_batches: Vec::new(),
        float32: false,
        bench: 0,
        profile: false,
        chunk: None,
        compress: None,
        fused_fitting: None,
        grouped_fitting: None,
        tiled_fitting: None,
        wide_forces: None,
        block_sums: None,
        inline_tables: None,
        device_sums: None,
        device_pack: None,
    };
    while let Some(flag) = args.next() {
        let mut value = || args.next().ok_or(USAGE);
        match flag.as_str() {
            "--precision" => {
                options.float32 = match value()?.as_str() {
                    "float32" => true,
                    "float64" => false,
                    other => return Err(format!("unknown precision {other:?}").into()),
                }
            }
            "--bench" => options.bench = value()?.parse()?,
            "--chunk" => options.chunk = Some(value()?.parse()?),
            "--member" => options.members.push(value()?),
            "--batch" => {
                options.batch = value()?.parse()?;
                if options.batch == 0 {
                    return Err("--batch takes at least one frame".into());
                }
            }
            "--bench-batches" => {
                for size in value()?.split(',') {
                    options.bench_batches.push(size.parse()?);
                }
                if options.bench_batches.contains(&0) {
                    return Err("--bench-batches takes sizes of at least one frame".into());
                }
            }
            "--fused-fitting" => options.fused_fitting = Some(value()?.parse()?),
            "--wide-forces" => options.wide_forces = Some(value()?.parse()?),
            "--block-sums" => options.block_sums = Some(value()?.parse()?),
            "--device-sums" => options.device_sums = Some(value()?.parse()?),
            "--device-pack" => options.device_pack = Some(value()?.parse()?),
            "--grouped-fitting" => {
                options.grouped_fitting = Some(match value()?.as_str() {
                    "on" => true,
                    "off" => false,
                    other => {
                        return Err(
                            format!("--grouped-fitting takes on or off, not {other:?}").into()
                        )
                    }
                })
            }
            "--inline-tables" => {
                options.inline_tables = Some(match value()?.as_str() {
                    "on" => true,
                    "off" => false,
                    other => {
                        return Err(format!("--inline-tables takes on or off, not {other:?}").into())
                    }
                })
            }
            "--tiled-fitting" => {
                options.tiled_fitting = Some(match value()?.as_str() {
                    "on" => true,
                    "off" => false,
                    other => {
                        return Err(format!("--tiled-fitting takes on or off, not {other:?}").into())
                    }
                })
            }
            "--compress" => {
                let text = value()?;
                let (rmin, step) = text.split_once(':').unwrap_or((&text, "0.01"));
                options.compress = Some((rmin.parse()?, step.parse()?));
            }
            "--profile" => options.profile = true,
            _ => return Err(USAGE.into()),
        }
    }
    if !options.bench_batches.is_empty() && options.bench == 0 {
        return Err("--bench-batches needs --bench K".into());
    }
    Ok(options)
}

/// One pass of the bench: into `kept` when it holds an evaluation (one frame
/// by one model), as the engine's MD loop does, else a pass of its own.
fn pass<P: Scalar>(
    gpu: &mut GpuPotential<P>,
    batch: &[&Frame],
    members: usize,
    kept: &mut Option<Evaluation>,
) -> omnimd_ml_contract::Result<()> {
    match kept {
        Some(out) => gpu.evaluate_into(batch[0], out),
        None => gpu.evaluate_frames(batch, members).map(drop),
    }
}

/// The check pass of the kept evaluation, outside the timed loops: every
/// value set to NaN, one more pass written into it, asserted to be in
/// place, validated, and held to the first evaluation of the frame on a line
/// of stderr (`check_pass`): whether the energy has its bits, the largest
/// differences of the forces and of the virial (null when a value is not a
/// number), whether every value is finite, and the searches launched so far
/// with those whose input the device packed.
fn check_pass<P: Scalar>(
    gpu: &mut GpuPotential<P>,
    frame: &Frame,
    out: &mut Evaluation,
    first: &Evaluation,
    line: usize,
) -> Result<(), Box<dyn std::error::Error>> {
    out.energy = f64::NAN;
    out.virial = [[f64::NAN; 3]; 3];
    out.forces
        .iter_mut()
        .for_each(|force| *force = [f64::NAN; 3]);
    let address = out.forces.as_ptr();
    gpu.evaluate_into(frame, out)?;
    if out.forces.as_ptr() != address {
        return Err("the check pass did not write in place".into());
    }
    out.validate(frame.positions.len())?;
    let gap = |a: &f64, b: &f64| {
        let gap = (a - b).abs();
        if gap.is_nan() {
            f64::INFINITY
        } else {
            gap
        }
    };
    let largest =
        |a: &[f64], b: &[f64]| a.iter().zip(b).fold(0.0_f64, |m, (a, b)| m.max(gap(a, b)));
    let forces = |e: &Evaluation| e.forces.iter().flatten().copied().collect::<Vec<f64>>();
    let virial = |e: &Evaluation| e.virial.iter().flatten().copied().collect::<Vec<f64>>();
    let (forces, virials) = (
        largest(&forces(out), &forces(first)),
        largest(&virial(out), &virial(first)),
    );
    let finite = out.energy.is_finite()
        && out
            .forces
            .iter()
            .flatten()
            .chain(out.virial.iter().flatten())
            .all(|v| v.is_finite());
    let number = |v: f64| {
        if v.is_finite() {
            serde_json::json!(v)
        } else {
            serde_json::Value::Null
        }
    };
    eprintln!(
        "{}",
        serde_json::json!({"check_pass": {"frame": line, "in_place": true,
            "energy_bits_same": out.energy.to_bits() == first.energy.to_bits(),
            "forces_max_abs_diff": number(forces), "virials_max_abs_diff": number(virials),
            "finite": finite && out.forces.len() == first.forces.len(),
            "searches": gpu.searches(), "device_packs": gpu.device_packs()}})
    );
    Ok(())
}

fn evaluate<P: Scalar>(
    options: &Options,
    models: &[&Model],
    device: Arc<Device>,
) -> Result<(), Box<dyn std::error::Error>> {
    let multiprocessors = device.multiprocessors();
    let mut gpu = GpuPotential::<P>::committee(models, device)?;
    let members = gpu.models();
    if let Some(chunk) = options.chunk {
        gpu.set_chunk_atoms(chunk);
    }
    if let Some(rows) = options.fused_fitting {
        gpu.set_fused_fitting_max_rows(rows);
    }
    if let Some(on) = options.grouped_fitting {
        if gpu.set_grouped_fitting(on) != on {
            return Err("this model's fitting nets or this cuBLAS take no grouped products".into());
        }
    }
    if let Some(centers) = options.wide_forces {
        gpu.set_wide_force_centers(Some(centers));
    }
    if let Some(centers) = options.block_sums {
        gpu.set_block_sums_centers(Some(centers));
    }
    if options.inline_tables.is_some() {
        gpu.set_inline_tables(options.inline_tables);
    }
    if options.device_sums.is_some() {
        gpu.set_device_sums_centers(options.device_sums);
    }
    if options.device_pack.is_some() {
        gpu.set_device_pack_atoms(options.device_pack);
    }
    let mut build_seconds = 0.0;
    if let Some((min_distance, step)) = options.compress {
        let start = Instant::now();
        gpu.compress(min_distance, step)?;
        build_seconds = start.elapsed().as_secs_f64();
    }
    if let Some(on) = options.tiled_fitting {
        if gpu.set_tiled_fitting(on) != on {
            return Err("this model's fitting nets have no tiled first layer".into());
        }
    }
    eprintln!(
        "precision: network {}, chunk {} atoms, embedding {}{}",
        P::SUFFIX,
        gpu.chunk_atoms(),
        match (gpu.is_compressed(), gpu.looks_up_tables()) {
            (true, true) => "tabulated, looked up by the kernels",
            (true, false) => "tabulated",
            (false, _) => "exact",
        },
        match (members, options.batch) {
            (1, 1) => String::new(),
            (members, batch) => format!(", {members} models, batches of {batch} frames"),
        }
    );
    if gpu.is_compressed() {
        let (bytes, pieces) = gpu.table_size();
        eprintln!(
            "tables: {:.1} MiB on the device, {pieces} pieces, made in {build_seconds:.2} s",
            bytes as f64 / (1 << 20) as f64
        );
    }
    let capacity = gpu.force_capacity(gpu.is_compressed());
    if capacity.iter().any(Option::is_some) {
        let parts: Vec<String> = capacity
            .iter()
            .map(|blocks| match blocks {
                Some([a, b, c, d]) => format!("{a} {b} {c} {d}"),
                None => "-".into(),
            })
            .collect();
        eprintln!(
            "force blocks at once (wide with sums, narrow with sums, wide, narrow): {} on {multiprocessors} multiprocessors",
            parts.join("; ")
        );
    }
    let input = std::io::stdin();
    if !options.bench_batches.is_empty() {
        let mut frames: Vec<Frame> = Vec::new();
        for (line_number, line) in input.lock().lines().enumerate() {
            let line = line?;
            if !line.trim().is_empty() {
                frames.push(
                    serde_json::from_str(&line)
                        .map_err(|e| format!("frame {}: {e}", line_number + 1))?,
                );
            }
        }
        for &size in &options.bench_batches {
            let Some(batch) = frames.get(..size) else {
                return Err(format!("a batch of {size} needs as many frames").into());
            };
            let batch: Vec<&Frame> = batch.iter().collect();
            let natoms: usize = batch.iter().map(|frame| frame.positions.len()).sum();
            // Twice before the clock starts: the first pass of a size sets up
            // buffers and tables, the second runs with them.
            gpu.evaluate_frames(&batch, members)?;
            gpu.evaluate_frames(&batch, members)?;
            let passes = (options.bench / (size * members)).max(20);
            let start = Instant::now();
            for _ in 0..passes {
                gpu.evaluate_frames(&batch, members)?;
            }
            let ms = start.elapsed().as_secs_f64() * 1e3 / passes as f64;
            eprintln!(
                "{}",
                serde_json::json!({"frames": size, "natoms": natoms, "models": members,
                    "precision": P::SUFFIX, "ms_per_eval": ms, "evaluations": passes,
                    "ms_per_frame_and_model": ms / (size * members) as f64,
                    "table_fallbacks": gpu.table_fallbacks(),
                    "tables_looked_up": gpu.tables_looked_up(),
                    "force_threads": gpu.force_threads(),
                    "force_sums": gpu.force_sums(),
                    "sums_on_device": gpu.sums_on_device(),
                    "count_downloads": gpu.count_downloads(),
                    "searches": gpu.searches(),
                    "device_packs": gpu.device_packs()})
            );
        }
        return Ok(());
    }
    let mut lines = input.lock().lines().enumerate();
    let mut out = std::io::BufWriter::new(std::io::stdout().lock());
    loop {
        // The next batch of frames, with their lines.
        let mut frames: Vec<Frame> = Vec::with_capacity(options.batch);
        let mut line_numbers = Vec::with_capacity(options.batch);
        while frames.len() < options.batch {
            let Some((line_number, line)) = lines.next() else {
                break;
            };
            let line = line?;
            if line.trim().is_empty() {
                continue;
            }
            frames.push(
                serde_json::from_str(&line)
                    .map_err(|e| format!("frame {}: {e}", line_number + 1))?,
            );
            line_numbers.push(line_number);
        }
        let Some(&first_line) = line_numbers.first() else {
            break;
        };
        let batch: Vec<&Frame> = frames.iter().collect();
        let natoms: usize = frames.iter().map(|frame| frame.positions.len()).sum();
        let fallbacks = gpu.table_fallbacks();
        let evaluations = gpu.evaluate_frames(&batch, members)?;
        // The potential counts the frames outside its tables and does not
        // say which of a batch they were.
        let outside = gpu.table_fallbacks() - fallbacks;
        if outside > 0 {
            let which = match frames.len() {
                1 => format!("frame {}", first_line + 1),
                n => format!(
                    "{outside} of the {n} frames from frame {} on",
                    first_line + 1
                ),
            };
            eprintln!("note: {which} left the embedding table range; the exact networks were used");
        }
        for (line_number, &truncated) in line_numbers.iter().zip(gpu.truncated_frames()) {
            if truncated {
                eprintln!(
                    "warning: frame {} has more neighbors than sel; nearest kept",
                    line_number + 1
                );
            }
        }
        // One frame by one model is written into an evaluation kept from one
        // pass to the next, as the engine's MD loop does (`eval_into`); a
        // batch or a committee is a pass of its own each time.
        let mut kept =
            (frames.len() == 1 && members == 1 && (options.bench > 0 || options.profile))
                .then(|| evaluations[0][0].clone());
        if options.bench > 0 {
            pass(&mut gpu, &batch, members, &mut kept)?;
            let start = Instant::now();
            for _ in 0..options.bench {
                pass(&mut gpu, &batch, members, &mut kept)?;
            }
            let ms = start.elapsed().as_secs_f64() * 1e3 / options.bench as f64;
            let mut record = serde_json::json!({"frame": first_line + 1, "natoms": natoms,
                "precision": P::SUFFIX, "ms_per_eval": ms, "evaluations": options.bench,
                "table_fallbacks": gpu.table_fallbacks(),
                "tables_looked_up": gpu.tables_looked_up(),
                "force_threads": gpu.force_threads(),
                "force_sums": gpu.force_sums(),
                "sums_on_device": gpu.sums_on_device(),
                "count_downloads": gpu.count_downloads(),
                "searches": gpu.searches(),
                "device_packs": gpu.device_packs()});
            if members > 1 || options.batch > 1 {
                record["frames"] = frames.len().into();
                record["models"] = members.into();
                // One model's evaluation of one frame.
                record["ms_per_frame_and_model"] = (ms / (frames.len() * members) as f64).into();
            }
            eprintln!("{record}");
        }
        if options.profile {
            // Means over as many evaluations as the benchmark: each as it
            // runs otherwise, with a mark in the device's stream after every
            // stage.
            let rounds = options.bench.max(1);
            let mut sum = StageTimes::default();
            for _ in 0..rounds {
                gpu.set_profiling(true);
                pass(&mut gpu, &batch, members, &mut kept)?;
                if let Some(times) = gpu.stage_times() {
                    sum.add(times);
                }
            }
            gpu.set_profiling(false);
            eprintln!(
                "{}",
                serde_json::json!({"frame": first_line + 1, "evaluations": rounds,
                    "stages_ms": sum.mean(rounds),
                    "searches": gpu.searches(), "device_packs": gpu.device_packs()})
            );
        }
        if let Some(out) = kept.as_mut() {
            check_pass(&mut gpu, batch[0], out, &evaluations[0][0], first_line + 1)?;
        }
        for of_frame in &evaluations {
            match of_frame.as_slice() {
                [only] if members == 1 => serde_json::to_writer(&mut out, only)?,
                all => serde_json::to_writer(&mut out, all)?,
            }
            writeln!(out)?;
        }
        out.flush()?;
    }
    Ok(())
}

fn run() -> Result<(), Box<dyn std::error::Error>> {
    let options = options()?;
    let loaded = std::iter::once(&options.model)
        .chain(&options.members)
        .map(NativePotential::load)
        .collect::<Result<Vec<_>, _>>()?;
    let models: Vec<&Model> = loaded.iter().map(|potential| potential.model()).collect();
    let device = Arc::new(Device::new(0)?);
    eprintln!(
        "device: {} (sm_{}{})",
        device.name(),
        device.compute_capability().0,
        device.compute_capability().1
    );
    if options.float32 {
        evaluate::<f32>(&options, &models, device)
    } else {
        evaluate::<f64>(&options, &models, device)
    }
}

fn main() {
    if let Err(e) = run() {
        eprintln!("GPU evaluation stopped: {e}");
        std::process::exit(1);
    }
}
