"""Train DeePMD-kit's own examples with `dp train` and with omniMD, and compare the validation errors.

    python bench/m1_parity.py prepare WORK --examples DEEPMD_KIT/examples --tutorial DeePMD-kit_Tutorial
    python bench/m1_parity.py inputs  WORK --steps water=100000 nopbc=60000 ch4=10000 --seeds 4
    python bench/m1_parity.py train   WORK CASE omnimd|deepmd SEED --release TARGET/release
    python bench/m1_parity.py score   WORK --release TARGET/release [--export DIRECTORY_WITH_EXPORT_DEEPMD]
    python bench/m1_parity.py report  WORK OUT.json

This is the comparison of milestone M1: the same data, the same settings and
the same number of steps, several seeds of each program, every final model
scored on validation frames that no training has seen. Runs on the host
(Python with numpy, `report` also with scipy); DeePMD-kit runs in its image
through docker.

`WORK` is a new directory outside the repository; `prepare` fills
`WORK/data`, `inputs` writes one directory per run under `WORK/runs`, and
`train` does one run. A run that has its `done.json` is not repeated; what an
interrupted one left is renamed, not deleted, and the run starts anew.

The cases are three examples of DeePMD-kit v3.1.3:

- `water`: `examples/water/se_e2_a/input_torch.json`, the example for the
  PyTorch backend: 192 atoms, 320 training frames, the example's own 80
  validation frames (`data_3`).
- `nopbc`: `examples/nopbc/train/input.json`, frames of methane combustion
  without a cell: 2,062 frames of 7 to 10 atoms in three systems. The example
  has no validation frames, so `prepare` holds out a fifth of each system,
  drawn once with a fixed seed. Frames with the same coordinates (the example
  has 21 pairs) stay on one side.
- `ch4`: the quick-start tutorial (`doc/getting-started/quick_start.ipynb`;
  its archive is linked there), one methane molecule in a periodic box, with
  the archive's split: 161 training and 40 validation frames.

What is changed from the examples, for both programs alike:

- `batch_size`: omniMD has neither `"auto"` nor batches by system. Where
  `"auto"` is one number (`ch4`, 7) both get that number; for `nopbc`, where
  it is 5, 4 and 4, both get 4. `water` has 1 in the example.
- The number of steps (`--steps`). `decay_steps` is scaled with it, so that
  the learning rate goes through the example's number of stages between the
  example's limits.
- The input statistics and the energy bias come from all training frames.
  omniMD always does that; DeePMD-kit does it with a large enough
  `data_stat_nbatch` (the examples: 20 batches a system, or the default 10).
- Seeds: seed `k` gives the descriptor and the fitting net `k` and the
  training `10 k`; `k = 1` is the examples' own setting.
"""
import argparse
import hashlib
import json
import math
import shutil
import statistics
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

IMAGE = 'ghcr.io/deepmodeling/deepmd-kit:3.1.3_cuda129'
MLMD = Path(__file__).resolve().parent.parent
PROGRAMS = ('omnimd', 'deepmd')
SPLIT_SEED = 20261221
ALL_BATCHES = 1_000_000  # `data_stat_nbatch`: more than any system has
# Batch size of both programs, and validation frames a line of the learning curve is taken over.
BATCH = {'water': (1, 3), 'nopbc': (4, 4), 'ch4': (7, 7)}


def sha256(path):
    digest = hashlib.sha256()
    with open(path, 'rb') as handle:
        for block in iter(lambda: handle.read(1 << 20), b''):
            digest.update(block)
    return digest.hexdigest()


def write_json(path, value):
    path.write_text(json.dumps(value, indent=1) + '\n', encoding='utf-8', newline='\n')


def read_json(path):
    return json.loads(path.read_text(encoding='utf-8'))


def without_comments(value):
    if isinstance(value, dict):
        return {k: without_comments(v) for k, v in value.items() if not k.startswith('_comment')}
    return value


# --- data ---------------------------------------------------------------------------------------

def read_system(path):
    """A DeePMD npy system: type map, types, whether it has a cell, and its frames, the sets joined."""
    sets = sorted(path.glob('set.*'))
    system = {'type_map': (path / 'type_map.raw').read_text().split(),
              'types': np.loadtxt(path / 'type.raw', dtype=int, ndmin=1), 'nopbc': (path / 'nopbc').exists()}
    keys = ['coord', 'energy', 'force'] + ([] if system['nopbc'] else ['box'])
    for key in keys:
        system[key] = np.concatenate([np.load(s / f'{key}.npy') for s in sets])
    return system


def write_system(path, system, rows):
    """The frames `rows` as a system of one set, with the numbers as the source stores them."""
    (path / 'set.000').mkdir(parents=True)
    (path / 'type_map.raw').write_text(''.join(f'{t}\n' for t in system['type_map']), newline='\n')
    (path / 'type.raw').write_text(''.join(f'{t}\n' for t in system['types']), newline='\n')
    if system['nopbc']:
        (path / 'nopbc').write_text('')
    for key in ('coord', 'energy', 'force', 'box'):
        if key in system:
            np.save(path / 'set.000' / f'{key}.npy', system[key][rows])


def write_dataset(path, systems):
    """The systems `[(name, system)]` as one omnimd-dataset-jsonl-v1 file. DeePMD-kit widens the
    float32 numbers of its examples to float64; so does this."""
    type_map = systems[0][1]['type_map']
    index = 0
    with path.open('x', encoding='utf-8', newline='\n') as out:
        header = {'schema': 'omnimd-dataset-jsonl-v1', 'type_map': type_map, 'units': 'EvAngstrom',
                  'virial_convention': 'MinusDEpsilonRow', 'source': path.stem, 'selected_sets': []}
        out.write(json.dumps({'kind': 'header', 'header': header}) + '\n')
        for name, system in systems:
            if system['type_map'] != type_map:
                raise SystemExit(f'{name}: another type map')
            species = [type_map[t] for t in system['types']]
            wide = {k: np.asarray(system[k], dtype=np.float64) for k in ('coord', 'energy', 'force', 'box')
                    if k in system}
            for row in range(len(wide['energy'])):
                frame = {'positions': wide['coord'][row].reshape(-1, 3).tolist(), 'species': species,
                         'cell': wide['box'][row].reshape(3, 3).tolist() if 'box' in wide else None,
                         'units': 'EvAngstrom'}
                labels = {'energy': float(wide['energy'].reshape(-1)[row]),
                          'forces': wide['force'][row].reshape(-1, 3).tolist(), 'virial': None}
                out.write(json.dumps({'kind': 'frame', 'data': {
                    'index': index, 'id': f'{name}/{row}', 'frame': frame, 'labels': labels}}) + '\n')
                index += 1
        out.write(json.dumps({'kind': 'completed', 'frames': index, 'source_sha256': {}}) + '\n')


def held_out(coord, rng, share=0.2):
    """Rows held out for validation: a share of the distinct frames, equal frames together."""
    _, group = np.unique(coord, axis=0, return_inverse=True)
    group = group.reshape(-1)
    groups = group.max() + 1
    chosen = rng.choice(groups, size=round(share * groups), replace=False)
    return np.isin(group, chosen)


def prepare(args):
    data = args.work / 'data'
    water = args.examples / 'water' / 'data'
    nopbc = args.examples / 'nopbc' / 'data'
    tutorial = args.tutorial / '00.data'
    for path in (water, nopbc, tutorial):
        if not path.is_dir():
            raise SystemExit(f'{path}: no such directory (--tutorial takes the extracted archive)')
    data.mkdir(parents=True, exist_ok=False)
    sources = {
        'water': {'train': [water / f'data_{k}' for k in range(3)], 'valid': [water / 'data_3']},
        'ch4': {'train': [tutorial / 'training_data'], 'valid': [tutorial / 'validation_data']},
    }
    parts = {case: {part: [(p.name, read_system(p)) for p in paths] for part, paths in split.items()}
             for case, split in sources.items()}
    rng = np.random.default_rng(SPLIT_SEED)
    parts['nopbc'] = {'train': [], 'valid': []}
    for path in sorted(p for p in nopbc.iterdir() if (p / 'type.raw').is_file()):
        system = read_system(path)
        out = held_out(system['coord'], rng)
        for part, rows in (('train', ~out), ('valid', out)):
            parts['nopbc'][part].append((path.name, {
                k: v[rows] if k in ('coord', 'energy', 'force') else v for k, v in system.items()}))
    manifest = {'split_seed_nopbc': SPLIT_SEED, 'cases': {}}
    for case, split in parts.items():
        entry = manifest['cases'][case] = {}
        for part, systems in split.items():
            for name, system in systems:
                write_system(data / case / part / name, system, slice(None))
            write_dataset(data / case / f'{part}.jsonl', systems)
            entry[part] = {'frames': {n: len(s['energy']) for n, s in systems},
                           'atoms': {n: len(s['types']) for n, s in systems},
                           'jsonl_sha256': sha256(data / case / f'{part}.jsonl')}
        # No validation frame may be a training frame.
        for name, system in split['valid']:
            for other, train in split['train']:
                if train['coord'].shape[1] == system['coord'].shape[1] and list(train['types']) == list(system['types']):
                    nearest = min(np.abs(train['coord'] - x).max(axis=1).min() for x in system['coord'])
                    if nearest == 0.0:
                        raise SystemExit(f'{case}: a validation frame of {name} is in the training data ({other})')
                    entry['valid'].setdefault('nearest_training_frame_A', {})[f'{name}:{other}'] = float(nearest)
    configs = {'water': args.examples / 'water' / 'se_e2_a' / 'input_torch.json',
               'nopbc': args.examples / 'nopbc' / 'train' / 'input.json',
               'ch4': args.tutorial / '01.train' / 'input.json'}
    for case, path in configs.items():
        shutil.copyfile(path, data / case / 'example-input.json')
        manifest['cases'][case]['example_input_sha256'] = sha256(path)
    manifest['sources'] = {}
    for root, label in ((water, 'examples/water/data'), (nopbc, 'examples/nopbc/data'),
                        (tutorial, 'DeePMD-kit_Tutorial/00.data')):
        for path in sorted(root.rglob('*')):
            if path.is_file() and (root is not tutorial or 'abacus_md' not in path.parts):
                manifest['sources'][f'{label}/{path.relative_to(root).as_posix()}'] = sha256(path)
    write_json(data / 'manifest.json', manifest)
    print(json.dumps(manifest['cases'], indent=1))


# --- the two programs' inputs -------------------------------------------------------------------

def config(work, case, steps, seed):
    """The example's input with the changes named at the top, still in DeePMD-kit's words."""
    example = without_comments(read_json(work / 'data' / case / 'example-input.json'))
    batch, shown = BATCH[case]
    training = example['training']
    rate = example['learning_rate']
    scaled = rate['decay_steps'] * steps / training['numb_steps']
    if scaled != int(scaled) or scaled < 1:
        raise SystemExit(f'{case}: {steps} steps do not scale the decay of every {rate["decay_steps"]} of '
                         f'{training["numb_steps"]} to a whole number')
    rate['decay_steps'] = int(scaled)
    model = example['model']
    model['descriptor']['seed'] = model['fitting_net']['seed'] = seed
    model['data_stat_nbatch'] = ALL_BATCHES
    data = work / 'data' / case
    systems = {part: [f'/w/data/{case}/{part}/{p.name}' for p in sorted((data / part).iterdir())]
               for part in ('train', 'valid')}
    example['training'] = {
        'training_data': {'systems': systems['train'], 'batch_size': batch},
        # The frames a line of the learning curve shows: display only.
        'validation_data': {'systems': systems['valid'], 'batch_size': batch, 'numb_btch': shown // batch},
        'numb_steps': steps, 'seed': 10 * seed, 'disp_file': 'lcurve.out',
        'disp_freq': max(1, steps // 500), 'save_freq': steps // 5, 'max_ckpt_keep': 10,
    }
    return example


def request(work, case, run, example):
    """The same run for `omnimd-native-gpu-train`."""
    training = example['training']
    model = {k: v for k, v in example['model'].items() if k != 'data_stat_nbatch'}
    model = json.loads(json.dumps(model))
    for part in (model['descriptor'], model['fitting_net']):
        if part.pop('precision', 'float64') != 'float64':
            raise SystemExit(f'{case}: the example is not in float64')
    data = (work / 'data' / case).resolve().as_posix()
    out = run.resolve().as_posix()
    rate = {k: v for k, v in example['learning_rate'].items() if k != 'type'}
    loss = {k: v for k, v in example['loss'].items() if k != 'type'}
    assert example['learning_rate']['type'] == 'exp' and example['loss']['type'] == 'ener'
    return {
        'model': model, 'dataset': f'{data}/train.jsonl', 'output': f'{out}/model.native.json',
        'precision': 'float64', 'learning_rate': rate, 'loss': loss,
        'training': {'numb_steps': training['numb_steps'], 'batch_size': training['training_data']['batch_size'],
                     'seed': training['seed'], 'disp_freq': training['disp_freq'],
                     'disp_file': f'{out}/lcurve.out', 'save_freq': training['save_freq'],
                     'validation_data': {'dataset': f'{data}/valid.jsonl', 'numb_btch': BATCH[case][1]}},
    }


def run_dir(work, case, program, seed):
    return work / 'runs' / case / f'{program}-s{seed}'


def inputs(args):
    steps = dict(item.split('=') for item in args.steps)
    seeds = {case: args.seeds for case in steps}
    seeds.update({case: int(n) for case, n in (item.split('=') for item in args.case_seeds)})
    for case, count in steps.items():
        for seed in range(args.first_seed, args.first_seed + seeds[case]):
            example = config(args.work, case, int(count), seed)
            for program in PROGRAMS:
                run = run_dir(args.work, case, program, seed)
                run.mkdir(parents=True, exist_ok=False)
                write_json(run / 'input.json', example if program == 'deepmd'
                           else request(args.work, case, run, example))
                print(run.relative_to(args.work).as_posix())


# --- one training -------------------------------------------------------------------------------

def host(path):
    return Path(path).resolve().as_posix()


def in_image(work, name, script):
    """`script` in the DeePMD-kit image, with WORK at /w and this `mlmd` at /mlmd, read only."""
    return subprocess.run(['docker', 'run', '--rm', '--name', name, '--gpus', 'all', '--cpus', '4',
                           '--cpu-shares', '128', '-e', 'OMP_NUM_THREADS=4', '-e', 'PYTHONDONTWRITEBYTECODE=1',
                           # Without it the cache grows to the whole card in the periodic cases; no number changes
                           '-e', 'PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True',
                           '-v', f'{host(work)}:/w', '-v', f'{host(MLMD)}:/mlmd:ro', IMAGE, 'bash', '-c', script],
                          capture_output=True, text=True, encoding='utf-8', errors='replace')


def last_values(curve):
    lines = [line for line in curve.read_text().splitlines() if line.strip() and not line.startswith('#')]
    return [float(v) for v in lines[-1].split()] if lines else []


def tool(release, name):
    path = Path(release) / name
    return host(path if path.exists() else path.with_suffix('.exe'))


def train(args):
    run = run_dir(args.work, args.case, args.program, args.seed)
    if (run / 'done.json').exists():
        print(f'{run}: done before')
        return
    if sorted(p.name for p in run.iterdir()) != ['input.json']:
        number = 1 + len(list(run.parent.glob(f'{run.name}.stopped-*')))
        kept = run.with_name(f'{run.name}.stopped-{number}')
        run.rename(kept)
        run.mkdir()
        shutil.copyfile(kept / 'input.json', run / 'input.json')
        print(f'{run}: an interrupted run is kept as {kept.name}')
    started = time.strftime('%Y-%m-%dT%H:%M:%S%z')
    if args.program == 'omnimd':
        exe = tool(args.release, 'omnimd-native-gpu-train')
        with (run / 'train.log').open('w', encoding='utf-8') as log, (run / 'summary.json').open('w') as out:
            code = subprocess.run([exe, host(run / 'input.json')], stdout=out, stderr=log).returncode
        by = {'trainer_sha256': sha256(exe)}
        said = (run / 'train.log').read_text(encoding='utf-8', errors='replace')
        # A model that is no longer finite fails the check of its output before the loss is summed.
        diverged = 'nonfinite loss' in said or 'model output is missing or nonfinite' in said
    else:
        place = f'/w/runs/{args.case}/{run.name}'
        name = f'w1m1-{args.case}-s{args.seed}'
        # With the record of its frame order, which `deepmd_replay.py` reads.
        code = in_image(args.work, name, f'cd {place} && SAMPLER_RECORD=1 dp --pt train input.json > train.log 2>&1').returncode
        by = {'image': IMAGE}
        diverged = False
        if code == 0:
            final = read_json(run / 'input.json')['training']['numb_steps']
            left = in_image(args.work, name, f"""set -e; cd {place}
test "$(cat checkpoint)" = model.ckpt-{final}.pt
dp --pt freeze -o graph.pth
dp convert-backend graph.pth model.dp
python /mlmd/native/tools/convert_deepmd.py model.dp model.native.json --units EvAngstrom --geometry dpmodel
rm model.dp""")
            (run / 'freeze.log').write_text(left.stdout + left.stderr, encoding='utf-8')
            code = left.returncode
    values = last_values(run / 'lcurve.out') if (run / 'lcurve.out').exists() else []
    diverged = diverged or not all(math.isfinite(v) for v in values)
    if code != 0 and not diverged:
        raise SystemExit(f'{run}: failed with exit code {code}; see its logs')
    write_json(run / 'done.json', {
        'case': args.case, 'program': args.program, 'seed': args.seed, 'diverged': diverged, 'started': started,
        'ended': time.strftime('%Y-%m-%dT%H:%M:%S%z'), **by,
        'model_sha256': None if diverged else sha256(run / 'model.native.json')})
    print(f'{run}: ' + ('diverged' if diverged else 'done'))


# --- scoring ------------------------------------------------------------------------------------

def finished(work):
    """Every run that has ended, by case, program and seed."""
    found = [(read_json(path), path.parent) for path in sorted((work / 'runs').glob('*/*/done.json'))
             if '.stopped-' not in path.parent.name]
    return sorted(found, key=lambda item: (item[0]['case'], item[0]['program'], item[0]['seed']))


def dp_test_errors(prefix):
    """The errors over all frames from the detail files of `dp test`: they hold every number
    (label, prediction), where its printed summary weights the systems."""
    energy = np.loadtxt(f'{prefix}.e_peratom.out', ndmin=2)
    force = np.loadtxt(f'{prefix}.f.out', ndmin=2)
    de, df = energy[:, 1] - energy[:, 0], force[:, 3:] - force[:, :3]
    return {'frames': len(de), 'atoms': len(df),
            'energy_rmse_per_atom': float(np.sqrt(np.mean(de ** 2))), 'energy_mae_per_atom': float(np.mean(np.abs(de))),
            'force_rmse': float(np.sqrt(np.mean(df ** 2))), 'force_mae': float(np.mean(np.abs(df)))}


def score(args):
    """Every trained model on the validation frames with both programs' test tools. omniMD's models
    reach `dp test` through `--export`, a directory with `export_deepmd.py` (native/tools has it once
    the export is merged); without it only DeePMD-kit's models are scored by both."""
    export = args.export or (MLMD / 'native' / 'tools' if (MLMD / 'native/tools/export_deepmd.py').exists() else None)
    todo = [(done, run) for done, run in finished(args.work) if not done['diverged'] and not (run / 'score.json').exists()]
    tester = tool(args.release, 'omnimd-native-gpu-test')
    by_dp = [(done, run) for done, run in todo if done['program'] == 'deepmd' or export]
    if by_dp:
        lines = ['set -e']
        for done, run in by_dp:
            here = '/w/' + run.relative_to(args.work).as_posix()
            lines += [f'cd {here}', 'rm -f detail.*']
            if done['program'] == 'omnimd':
                lines += ['python /w/export/export_deepmd.py model.native.json model.dp > export.log 2>&1',
                          'dp convert-backend model.dp graph.pth >> export.log 2>&1', 'rm model.dp']
            lines.append(f"dp --pt test -m graph.pth -s /w/data/{done['case']}/valid -d detail > dp-test.log 2>&1")
        if export:
            (args.work / 'export').mkdir(exist_ok=True)
            for name in ('export_deepmd.py', 'convert_deepmd.py'):
                shutil.copyfile(Path(export) / name, args.work / 'export' / name)
        result = in_image(args.work, 'w1m1-score', '\n'.join(lines))
        if result.returncode != 0:
            raise SystemExit('dp test failed:\n' + (result.stdout + result.stderr)[-2000:])
    for done, run in todo:
        report = {'case': done['case'], 'program': done['program'], 'seed': done['seed']}
        for part in ('valid', 'train'):
            data = args.work / 'data' / done['case'] / f'{part}.jsonl'
            out = subprocess.run([tester, host(run / 'model.native.json'), host(data), '--precision', 'float64'],
                                 capture_output=True, text=True, check=True).stdout
            report[f'omnimd_test_{part}'] = json.loads(out)
        if (done, run) in by_dp:
            report['dp_test_valid'] = dp_test_errors(run / 'detail')
        report['tester_sha256'] = sha256(tester)
        write_json(run / 'score.json', report)
        both = [report['omnimd_test_valid']['all']] + ([report['dp_test_valid']] if 'dp_test_valid' in report else [])
        print(f"{done['case']:6} {done['program']:7} s{done['seed']}  "
              + '   '.join(f"E {1e3 * r['energy_rmse_per_atom']:.5f} meV/atom  F {r['force_rmse']:.6f} eV/A" for r in both))


# --- the verdict --------------------------------------------------------------------------------

def compare(ours, theirs, bar, confidence):
    """Ratio of the geometric means and its two one-sided bounds (Welch's t on the logarithms)."""
    from scipy.stats import t
    x, y = np.log(ours), np.log(theirs)
    a, b = x.var(ddof=1) / len(x), y.var(ddof=1) / len(y)
    freedom = (a + b) ** 2 / (a ** 2 / (len(x) - 1) + b ** 2 / (len(y) - 1))
    middle, half = x.mean() - y.mean(), t.ppf(confidence, freedom) * math.sqrt(a + b)
    low, ratio, high = (math.exp(v) for v in (middle - half, middle, middle + half))
    verdict = 'met' if high <= bar else 'not decided' if ratio <= bar else 'missed'
    return {'ratio': ratio, 'low': low, 'high': high, 'degrees_of_freedom': freedom, 'verdict': verdict}


def report(args):
    runs = finished(args.work)
    result = {'bar': args.bar, 'one_sided_confidence': args.confidence, 'cases': {}}
    agreement, not_compared = 0.0, []
    ended = {run for _, run in runs}
    open_runs = [run for run in sorted((args.work / 'runs').glob('*/*'))
                 if (run / 'input.json').exists() and '.stopped-' not in run.name and run not in ended]
    for case in sorted({done['case'] for done, _ in runs} | {run.parent.name for run in open_runs}):
        rows = {program: [] for program in PROGRAMS}
        for done, run in runs:
            if done['case'] != case:
                continue
            row = {'seed': done['seed'], 'diverged': done['diverged']}
            if not done['diverged']:
                scored = read_json(run / 'score.json')
                omnimd, dp = scored['omnimd_test_valid']['all'], scored.get('dp_test_valid')
                own = omnimd if done['program'] == 'omnimd' else dp
                row.update({'energy_rmse_meV_per_atom': 1e3 * own['energy_rmse_per_atom'],
                            'force_rmse_eV_per_A': own['force_rmse'],
                            'energy_mae_meV_per_atom': 1e3 * own['energy_mae_per_atom'],
                            'force_mae_eV_per_A': own['force_mae'],
                            'train_energy_rmse_meV_per_atom': 1e3 * scored['omnimd_test_train']['all']['energy_rmse_per_atom'],
                            'train_force_rmse_eV_per_A': scored['omnimd_test_train']['all']['force_rmse'],
                            'model_sha256': done['model_sha256']})
                if dp:
                    row['dp_test_against_omnimd_test'] = max(
                        abs(dp[k] / omnimd[k] - 1) for k in ('energy_rmse_per_atom', 'force_rmse'))
                    agreement = max(agreement, row['dp_test_against_omnimd_test'])
                else:
                    not_compared.append(run.name)
            rows[done['program']].append(row)
        entry = result['cases'][case] = {'runs': rows}
        unfinished = [run.name for run in open_runs if run.parent.name == case]
        if unfinished:
            entry['unfinished'] = unfinished
        if any(row['diverged'] for row in rows['omnimd']):
            entry['verdict'] = 'missed: a run of omniMD diverged'
        elif unfinished or [r['seed'] for r in rows['omnimd']] != [r['seed'] for r in rows['deepmd']]:
            entry['verdict'] = 'none: runs without an end, or other seeds of one program: ' + ', '.join(unfinished)
        elif any(row['diverged'] for row in rows['deepmd']) or min(map(len, rows.values())) < 2:
            entry['verdict'] = 'not decided: too few runs, or one of DeePMD-kit diverged'
        else:
            for key in ('energy_rmse_meV_per_atom', 'force_rmse_eV_per_A'):
                entry[key] = compare(*([row[key] for row in rows[p]] for p in PROGRAMS), args.bar, args.confidence)
            found = [entry[k]['verdict'] for k in ('energy_rmse_meV_per_atom', 'force_rmse_eV_per_A')]
            entry['verdict'] = next(v for v in ('missed', 'not decided', 'met') if v in found)
        print(f'\n{case}: {entry["verdict"]}')
        print('| program | seed | energy RMSE, meV/atom | force RMSE, eV/A | of the training frames |\n|---|---:|---:|---:|---:|')
        for program, listed in rows.items():
            for row in listed:
                if row['diverged']:
                    print(f"| {program} | {row['seed']} | diverged | | |")
                else:
                    print(f"| {program} | {row['seed']} | {row['energy_rmse_meV_per_atom']:.4f} | {row['force_rmse_eV_per_A']:.5f}"
                          f" | {row['train_energy_rmse_meV_per_atom']:.4f}, {row['train_force_rmse_eV_per_A']:.5f} |")
        for key in ('energy_rmse_meV_per_atom', 'force_rmse_eV_per_A'):
            if key in entry:
                spread = {p: statistics.stdev([math.log(r[key]) for r in rows[p]]) for p in PROGRAMS}
                entry[key]['spread_of_logarithms'] = spread
                c = entry[key]
                print(f"{key}: ratio {c['ratio']:.3f} [{c['low']:.3f}, {c['high']:.3f}], seed spread "
                      + ', '.join(f'{p} {100 * s:.1f}%' for p, s in spread.items()) + f" -> {c['verdict']}")
    result['largest_difference_of_the_two_test_tools'] = agreement
    verdicts = [entry['verdict'] for entry in result['cases'].values()]
    # The two test tools must agree on every model before anything is said (the rule of the comparison).
    result['verdict'] = (f'none: the test tools differ by {agreement:.1e}' if agreement > args.tools_agree
                         else 'none: a case has no verdict' if any(v.startswith('none') for v in verdicts)
                         else 'missed' if any(v.startswith('missed') for v in verdicts)
                         else 'met' if all(v == 'met' for v in verdicts) else 'not decided')
    if not_compared:
        result['models_scored_by_one_tool_only'] = not_compared
        print(f'\nscored by one test tool only: {", ".join(not_compared)}')
    print(f"\nthe two test tools differ by at most {agreement:.1e} (relative)\nM1: {result['verdict']}")
    result['data'] = read_json(args.work / 'data' / 'manifest.json')
    result['inputs'] = {}
    for done, run in runs:
        result['inputs'].setdefault(done['case'], {}).setdefault(done['program'], read_json(run / 'input.json'))
        result.setdefault('made_by', {}).setdefault(done['program'], {k: done[k] for k in ('trainer_sha256', 'image') if k in done})
    with args.output_json.open('x', encoding='utf-8', newline='\n') as handle:
        json.dump(result, handle, indent=1)
        handle.write('\n')


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest='command', required=True)
    p = commands.add_parser('prepare')
    p.add_argument('work', type=Path)
    p.add_argument('--examples', type=Path, required=True)
    p.add_argument('--tutorial', type=Path, required=True)
    p = commands.add_parser('inputs')
    p.add_argument('work', type=Path)
    p.add_argument('--steps', nargs='+', required=True, metavar='CASE=STEPS')
    p.add_argument('--seeds', type=int, default=4)
    p.add_argument('--case-seeds', nargs='*', default=[], metavar='CASE=SEEDS')
    p.add_argument('--first-seed', type=int, default=1)
    p = commands.add_parser('train')
    p.add_argument('work', type=Path)
    p.add_argument('case')
    p.add_argument('program', choices=PROGRAMS)
    p.add_argument('seed', type=int)
    p.add_argument('--release', type=Path, help='only omnimd: the directory of the built programs')
    p = commands.add_parser('score')
    p.add_argument('work', type=Path)
    p.add_argument('--release', type=Path, required=True)
    p.add_argument('--export', type=Path)
    p = commands.add_parser('report')
    p.add_argument('work', type=Path)
    p.add_argument('output_json', type=Path)
    p.add_argument('--bar', type=float, default=1.1)
    p.add_argument('--confidence', type=float, default=0.975)
    p.add_argument('--tools-agree', type=float, default=1e-4, help='no verdict past this difference of the test tools')
    args = parser.parse_args()
    sys.stdout.reconfigure(encoding='utf-8')
    {'prepare': prepare, 'inputs': inputs, 'train': train, 'score': score, 'report': report}[args.command](args)


if __name__ == '__main__':
    main()
