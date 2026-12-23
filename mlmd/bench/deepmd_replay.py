"""Replay a DeePMD-kit training run in omniMD, frame for frame (host, needs numpy).

    python bench/deepmd_replay.py DEEPMD_RUN_DIR DATASET.jsonl INITIAL.native.json <target>/release OUT_DIR
                                  [--record FILE] [--precision float64] [--seed 5] [--part STEPS] [--test TEST.jsonl]

The two trainers draw their own random numbers, so the models they train
from one request differ like two seeds of one trainer do. This takes the
randomness out: omniMD starts from DeePMD-kit's initial model and is given
the frames in the order DeePMD-kit took them, with the schedule and the loss
of that run. If the trainers compute the same step, omniMD then arrives at
DeePMD-kit's trained model (as far as rounding lets it: a long stretch at a
large learning rate amplifies the last digits).

- `DEEPMD_RUN_DIR` is what `deepmd_train.py` left of a run on systems that
  `dataset_to_deepmd.py` wrote from `DATASET.jsonl`: `input.json`,
  `train.log` and `model.native.json`, the trained model converted for
  omniMD.
- The order of the frames is DeePMD-kit's own record of it,
  `Sample_rank_0.txt`: the system and the frames of every step, which it
  writes with the environment variable `SAMPLER_RECORD=1`. It is read from
  the run, or from `--record FILE`: DeePMD-kit's order follows from the
  training seed, the systems, the batch size and the device, not from the
  model, so the record of a run with those (a small model, for a run that was
  not recorded) is the order of this one. With `validation_data` it follows
  from that and from `disp_freq` too: the validation frames come from the same
  random numbers. The `input.json` beside FILE must agree in all of these.
  The two trainers must have the same errors at the first step, or the replay
  stops; that alone does not show that the later steps are the right ones.
- A step of several frames is replayed as the batch it was. DeePMD-kit takes
  a batch from one system, so omniMD's own batches, which mix the systems, are
  not what a replay tests. The last batch of a system may have fewer frames;
  omniMD's batches all have one size, so the frames of such a batch are given
  several times over. The mean over them is the same (up to rounding), and a
  batch whose size does not divide the full one is refused.
- `INITIAL.native.json` is DeePMD-kit's model before the first step: the
  same request with `numb_steps` 1 and both learning rates at 1e-30, run
  through `deepmd_train.py` (DeePMD-kit draws the same networks and takes
  the same statistics for the same seeds). Adam's first step moves every
  number by the learning rate: 1e-30 is lost in rounding, but the 1e-12 used
  here until 2026-12-22 is not, and a run that amplifies small differences
  can end elsewhere for that alone.
- DeePMD-kit 3.1.3 rounds the prefactors of the loss to float32 (under NumPy 2),
  omniMD does not. So the two losses differ by up to 6e-8 of a prefactor
  even when all else is the same. A run can amplify that, and mere rounding
  too, to percents of the final errors. So before a difference at the end is
  read as a defect, replay the run from initial models whose numbers are changed by a
  relative 1e-14 and by 1e-12, and see where those end.
- The new `OUT_DIR` receives the requests and learning curves of the
  replay, omniMD's model, and `replay.json`: how far DeePMD-kit moved the
  parameters of every part of the model, how far omniMD's are from
  DeePMD-kit's afterwards, the errors of the steps DeePMD-kit displayed in
  both, and with `--test` the errors of both models on those frames
  (`omnimd-native-gpu-test`).

`omnimd-native-gpu-train` visits its frames in shuffled epochs and loads at
most 10,000 of them. So the replay goes in parts of `--part` steps. The
dataset of a part holds the frames of its steps, placed so that the shuffle of
the part's one epoch (SplitMix64 and Fisher-Yates from the training seed
and the part's first step, pinned by a unit test of the trainer) visits
them in DeePMD-kit's order. A part ends with the snapshot the trainer writes
there (`save_freq`); the next continues from that snapshot and its optimizer
state, and the trainer of a part is stopped once its snapshot is written.
That stop is by force and can end other work on the card with a device error:
with `--share-card` a part is a run of its own that ends one step after its
snapshot. Its `stop_lr` is the one that gives the same decay from one period to
the next, so that every step has the learning rate of the whole run (to the
last digits). That needs a first part longer than `decay_steps`, which the
trainer would replace in a shorter run; the script compares the rates of all
steps before it starts and refuses the rest. A dataset file may have 128 MiB,
which can ask for a smaller `--part` (about 5,000 frames of 192 atoms, so 5,000
steps of one frame or 1,250 of four).
"""
import argparse
import json
import math
import re
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

MASK = (1 << 64) - 1
GOLDEN = 0x9e3779b97f4a7c15


def first_epoch(count, seed):
    """The order in which `omnimd-native-gpu-train` visits `count` frames in the first epoch of a run."""
    state, order = seed & MASK, list(range(count))
    for i in range(count - 1, 0, -1):
        state = (state + GOLDEN) & MASK
        z = state
        z = ((z ^ (z >> 30)) * 0xbf58476d1ce4e5b9) & MASK
        z = ((z ^ (z >> 27)) * 0x94d049bb133111eb) & MASK
        z ^= z >> 31
        j = z % (i + 1)
        order[i], order[j] = order[j], order[i]
    return order


def numbers(value, out):
    if isinstance(value, bool):
        return
    if isinstance(value, (int, float)):
        out.append(float(value))
    elif isinstance(value, list):
        for item in value:
            numbers(item, out)
    elif isinstance(value, dict):
        for item in value.values():
            numbers(item, out)


def flat(value):
    out = []
    numbers(value, out)
    return np.array(out)


def nets(part):
    """The embedding nets a descriptor trains. se_e3 has the net of a pair of neighbor types at
    both places of its table: once each. (DeePMD-kit holds a net for either order and uses one;
    the conversion writes the one it uses to both places, so none here stands still unused.)"""
    table = part['embedding']
    if part['kind'] == 'se_e3':
        return [row[t:] for t, row in enumerate(table)]
    return table


def parts(model):
    """The trained numbers of a native model by what they belong to."""
    descriptor = model['descriptor']
    listed = descriptor['list'] if descriptor['kind'] == 'hybrid' else [descriptor]
    found = {f"embedding nets of descriptor {number} ({part['kind']})": flat(nets(part))
             for number, part in enumerate(listed)}
    found['fitting nets'] = flat(model['fitting'])
    return found


def order_settings(config):
    """What DeePMD-kit's order of the frames follows from, of a run's `input.json`."""
    training = config['training']

    def data(section):
        systems = section['systems']
        return {**section, 'systems': [Path(path).name for path in ([systems] if isinstance(systems, str) else systems)]}
    settings = {'seed': training.get('seed'), 'training_data': data(training['training_data'])}
    if training.get('validation_data'):
        settings |= {'validation_data': data(training['validation_data']), 'disp_freq': training.get('disp_freq')}
    return settings


def recorded_batches(text, of_system, batch):
    """The frames of every step from DeePMD-kit's record of its sampler, `batch` of them each: a
    batch with fewer (the last one of a system) is repeated, which leaves its mean as it is."""
    steps = []
    for line in text.splitlines():
        match = re.fullmatch(r'Step (\d+): sample system(\d+)\s+frame\[(\d+(?:,\s*\d+)*)\]', line.strip())
        if not match or int(match.group(1)) != len(steps):
            raise SystemExit(f'not the line of step {len(steps)}: {line!r}')
        system, rows = int(match.group(2)), [int(row) for row in match.group(3).split(',')]
        if system >= len(of_system) or max(rows) >= len(of_system[system]):
            raise SystemExit(f'step {len(steps)} has a system or a frame that the dataset has not: {line!r}')
        names = of_system[system]
        if len(rows) not in (min(batch, len(names)), len(names) % batch):
            raise SystemExit(f'step {len(steps)} has {len(rows)} frames, neither a batch of {batch} nor what is left of '
                             f'the {len(names)} frames of its system: not the record of this run')
        if batch % len(rows) != 0:
            raise SystemExit(f'step {len(steps)} has {len(rows)} frames: omniMD cannot take them as a batch of {batch}')
        steps.append([names[row] for row in rows] * (batch // len(rows)))
    return steps


def placed(batches, first, seed):
    """The file order of the frames of a part that begins at step `first`, so that the trainer visits
    them batch after batch. It seeds the frame order of a run from its seed and its first step, and visits
    file position order[k] as the k-th frame of the run: that position holds the k-th frame here."""
    visited = [name for names in batches for name in names]
    order = first_epoch(len(visited), seed ^ ((first * GOLDEN) & MASK))
    names = [None] * len(visited)
    for name, position in zip(visited, order):
        names[position] = name
    return names


def schedule(lr, steps):
    """The learning rate of every step of a run of `steps`, as the trainer has it (its `Schedule`),
    and the decay period in use: one no shorter than the run is replaced."""
    decay = lr['decay_steps']
    if decay >= steps:
        decay = 100 if steps // 10 > 100 else steps // 100 + 1
    rate = math.exp(math.log(max(lr['stop_lr'], 1e-10) / lr['start_lr']) / (steps / decay))
    return np.maximum(lr['start_lr'] * rate ** (np.arange(steps) // decay), lr['stop_lr']), decay


def part_rate(lr, total, last):
    """The `learning_rate` section of a run that ends one step after step `last` and has, up to there,
    the learning rate of the run of `total` steps with `lr`."""
    whole, decay = schedule(lr, total)
    decayed = lr['start_lr'] * (max(lr['stop_lr'], 1e-10) / lr['start_lr']) ** ((last + 1) / total)
    part = {'start_lr': lr['start_lr'], 'stop_lr': decayed, 'decay_steps': decay}
    if np.abs(schedule(part, last + 1)[0][:last] / whole[:last] - 1).max() > 1e-9:
        raise SystemExit(f'--share-card: a part that ends at step {last} cannot have the learning rate of the whole '
                         f'run, whose decay period is {decay} steps; take a larger --part, or go without --share-card')
    return part


def written(path):
    """Whether a file is there and no longer grows."""
    if not path.exists() or path.stat().st_size == 0:
        return False
    size = path.stat().st_size
    time.sleep(1.0)
    return path.stat().st_size == size


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('run', type=Path)
    parser.add_argument('dataset', type=Path)
    parser.add_argument('initial', type=Path)
    parser.add_argument('release', type=Path)
    parser.add_argument('out_dir', type=Path)
    parser.add_argument('--record', type=Path, help="DeePMD-kit's Sample_rank_0.txt, when the run has none")
    parser.add_argument('--precision', default='float64', choices=['float64', 'float32'])
    parser.add_argument('--seed', type=int, default=5)
    parser.add_argument('--part', type=int, help='steps per part; its frames are at most 10000 (default: 5000 steps, or as many as that allows)')
    parser.add_argument('--test', type=Path)
    parser.add_argument('--share-card', action='store_true', help='never stop a trainer by force')
    args = parser.parse_args()
    # The order the trainer's unit test pins (`frame_order_is_a_reproducible_permutation`).
    assert first_epoch(12, 5) == [7, 1, 8, 10, 6, 9, 0, 5, 11, 3, 4, 2]
    header, frames = None, {}
    with args.dataset.open(encoding='utf-8') as handle:
        for line in handle:
            record = json.loads(line)
            if record['kind'] == 'header':
                header = record
            elif record['kind'] == 'frame':
                frames[record['data']['id']] = line
    # DeePMD-kit numbers the systems in the order deepmd_train.py gave them, sorted by path, and the
    # frames of a system as dataset_to_deepmd.py wrote them: in the order of the dataset.
    systems = sorted({name.split('/')[0] for name in frames})
    of_system = [[name for name in frames if name.split('/')[0] == system] for system in systems]
    config = json.loads((args.run / 'input.json').read_text(encoding='utf-8'))
    total = config['training']['numb_steps']
    listed = config['training']['training_data']['systems']
    if isinstance(listed, str):
        raise SystemExit(f'the run gives its systems as one path, {listed!r}: the replay needs the list of them')
    listed = [Path(path).name for path in listed]
    if listed != systems:
        raise SystemExit(f'the run has the systems {listed}, the dataset {systems}: not the same data or order')
    batch = config['training']['training_data'].get('batch_size')
    if type(batch) is not int or not 1 <= batch <= 10000:
        raise SystemExit(f'batch_size {batch!r}: the replay needs one number for every system')
    if args.part is None:
        args.part = min(5000, 10000 // batch)
    if not 0 < args.part * batch <= 10000:
        raise SystemExit(f'--part is 1 to {10000 // batch} steps of {batch} frames: the trainer loads at most 10000 frames')
    record_file = args.record or args.run / 'Sample_rank_0.txt'
    if args.record:
        beside = args.record.parent / 'input.json'
        if not beside.exists():
            raise SystemExit(f'--record: {beside} is missing, so nothing tells that the record has the order of this run')
        other, own = order_settings(json.loads(beside.read_text(encoding='utf-8'))), order_settings(config)
        if other != own:
            raise SystemExit(f'--record is of a run with another order of the frames: {other} against {own}')
    steps = recorded_batches(record_file.read_text(encoding='utf-8'), of_system, batch)
    if len(steps) < total:
        raise SystemExit(f'{len(steps)} recorded steps for a run of {total}')
    steps = steps[:total]

    rate = config['learning_rate']
    # Before anything runs: the parts' learning rates, or the reason why there are none.
    part_rates = {last: part_rate(rate, total, last) for last in range(args.part, total, args.part)} if args.share_card else {}

    args.out_dir.mkdir(parents=True, exist_ok=False)
    out = args.out_dir.resolve()
    exe = args.release / 'omnimd-native-gpu-train'
    if not exe.exists():
        exe = exe.with_suffix('.exe')
    request = {'precision': args.precision,
               'learning_rate': {key: rate[key] for key in ('start_lr', 'stop_lr', 'decay_steps')},
               'loss': {key: value for key, value in config['loss'].items() if key != 'type'}}
    ours, model, state = {}, args.initial.resolve(), None
    for number, first in enumerate(range(0, total, args.part)):
        last = min(first + args.part, total)
        names = placed(steps[first:last], first, args.seed)
        dataset = out / f'part-{number}.jsonl'
        with dataset.open('w', encoding='utf-8', newline='\n') as handle:
            handle.write(json.dumps(header) + '\n')
            for index, name in enumerate(names):
                record = json.loads(frames[name])
                # An id of its own for every line; the group (up to the first '/') stays the system.
                record['data'].update(index=index, id=f'{name}#{index}')
                handle.write(json.dumps(record) + '\n')
            handle.write(json.dumps({'kind': 'completed', 'frames': len(names), 'source_sha256': {}}) + '\n')
        output = out / ('model.native.json' if last == total else f'part-{number}.native.json')
        training = {'numb_steps': total, 'batch_size': batch, 'seed': args.seed, 'disp_freq': 1,
                    'disp_file': (out / f'part-{number}.lcurve.out').as_posix()}
        if state is not None:
            training['optimizer_state'] = state.as_posix()
        if last < total:
            training['save_freq'] = last - first
        body = dict(request, model=model.as_posix(), dataset=dataset.as_posix(), output=output.as_posix(),
                    training=training)
        if args.share_card and last < total:
            training['numb_steps'] = last + 1
            body['learning_rate'] = part_rates[last]
        (out / f'part-{number}.json').write_text(json.dumps(body), encoding='utf-8')
        snapshot = Path(f'{output}.step-{last}')
        state = Path(f'{snapshot}.adam')
        with (out / f'part-{number}.log').open('w', encoding='utf-8') as log:
            process = subprocess.Popen([str(exe), str(out / f'part-{number}.json')], stdout=log, stderr=log)
            if last == total or args.share_card:
                process.wait()
                if last < total and process.returncode == 0:
                    output.unlink()  # the model one step past the part
            else:
                # The snapshot of the end of the part: its model, then its optimizer state.
                while process.poll() is None and not written(state):
                    time.sleep(1.0)
                process.kill()
                process.wait()
                # (The trainer reserves its output when it starts: a stopped part leaves it empty.)
                if output.exists() and output.stat().st_size == 0:
                    output.unlink()
        done = output if last == total else state
        if not done.exists():
            raise SystemExit((out / f'part-{number}.log').read_text(encoding='utf-8', errors='replace')[-1500:])
        dataset.unlink()
        for line in (out / f'part-{number}.lcurve.out').read_text(encoding='utf-8').splitlines():
            fields = line.split()
            # (A stopped part has gone on for some steps past its end: those are not of the replay.)
            if fields and fields[0].isdigit() and int(fields[0]) < last:
                ours[int(fields[0])] = (float(fields[1]), float(fields[2]))
        model = snapshot
        print(f'steps {first} to {last} of {total}', flush=True)

    # DeePMD-kit's log has the errors of the steps it displayed (its batch N is step N - 1 here).
    shown = []
    log = (args.run / 'train.log').read_text(encoding='utf-8', errors='replace')
    for match in re.finditer(r'Batch\s+(\d+): trn: .*?rmse_e = ([0-9.eE+-]+), rmse_f = ([0-9.eE+-]+)', log):
        step = int(match.group(1)) - 1
        if step in ours:
            shown.append({'step': step, 'deepmd_rmse_e_per_atom': float(match.group(2)),
                          'deepmd_rmse_f': float(match.group(3)), 'omnimd_rmse_e_per_atom': ours[step][0],
                          'omnimd_rmse_f': ours[step][1]})
    if not shown or shown[0]['step'] != 0:
        raise SystemExit("DeePMD-kit's log has no line for its first batch")
    first = shown[0]
    for theirs, mine in ((first['deepmd_rmse_e_per_atom'], first['omnimd_rmse_e_per_atom']),
                         (first['deepmd_rmse_f'], first['omnimd_rmse_f'])):
        # DeePMD-kit prints three digits.
        if abs(mine - theirs) > 6e-3 * abs(theirs):
            raise SystemExit(f'the first step differs ({mine} against {theirs}): not the same initial model or frame')

    deepmd = json.loads((args.run / 'model.native.json').read_text(encoding='utf-8'))
    omnimd = json.loads((out / 'model.native.json').read_text(encoding='utf-8'))
    initial = json.loads(args.initial.read_text(encoding='utf-8'))
    report = {'deepmd_run': args.run.as_posix(), 'record': record_file.as_posix(), 'steps': total,
              'batch_size': batch, 'steps_per_part': args.part, 'trainers_stopped_by_force': not args.share_card,
              'precision': args.precision, 'learning_rate': request['learning_rate'],
              'loss': request['loss'], 'displayed_steps': shown, 'parameters': {}}
    start = parts(initial)
    for (name, theirs), mine in zip(parts(deepmd).items(), parts(omnimd).values()):
        moved, apart = np.abs(theirs - start[name]), np.abs(theirs - mine)
        report['parameters'][name] = {'numbers': int(theirs.size), 'mean_change_by_deepmd': float(moved.mean()),
                                      'mean_difference': float(apart.mean()), 'largest_difference': float(apart.max())}
        print(f'{name}: DeePMD-kit moved {theirs.size} numbers by {moved.mean():.3e} on average; omniMD is '
              f'{apart.mean():.3e} away on average, {apart.max():.3e} at most')
    print('errors of the displayed steps (energy per atom, force), DeePMD-kit and omniMD: '
          + '; '.join(f"step {row['step']}: ({row['deepmd_rmse_e_per_atom']:.3g}, {row['deepmd_rmse_f']:.3g}) "
                      f"({row['omnimd_rmse_e_per_atom']:.3g}, {row['omnimd_rmse_f']:.3g})"
                      for row in (shown if len(shown) <= 6 else shown[:3] + shown[-3:])))
    if args.test:
        tester = args.release / 'omnimd-native-gpu-test'
        if not tester.exists():
            tester = tester.with_suffix('.exe')
        report['test'] = {'dataset': args.test.as_posix()}
        for name, path in (('deepmd', args.run / 'model.native.json'), ('omnimd', out / 'model.native.json')):
            scored = json.loads(subprocess.run([str(tester), str(path), str(args.test)], capture_output=True, text=True,
                                               check=True).stdout)
            report['test'][name] = {key: scored['all'][key] for key in ('force_rmse', 'energy_rmse_per_atom', 'frames')}
            print(f"{name}: test force RMSE {scored['all']['force_rmse']:.6f} eV/A, "
                  f"energy RMSE {scored['all']['energy_rmse_per_atom'] * 1e3:.4f} meV/atom")
    with (out / 'replay.json').open('x', encoding='utf-8', newline='\n') as handle:
        json.dump(report, handle, indent=1)
        handle.write('\n')


if __name__ == '__main__':
    sys.stdout.reconfigure(encoding='utf-8')
    main()
