"""Replay a DeePMD-kit training run in omniMD, frame for frame (host, needs numpy).

    python bench/deepmd_replay.py DEEPMD_RUN_DIR DATASET.jsonl INITIAL.native.json <target>/release OUT_DIR
                                  [--record FILE] [--precision float64] [--seed 5] [--part STEPS] [--test TEST.jsonl]
                                  [--share-card] [--change-start R --change-seed N] [--wrong-order N]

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
  stops after its first part; that alone does not show that the later steps are
  the right ones.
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
  relative 1e-14 and by 1e-12, and see where those end: `--change-start 1e-14
  --change-seed N` multiplies every trained number by 1 + 1e-14 or 1 - 1e-14,
  the sign drawn from N, and keeps that model as `start.native.json`.
- `--wrong-order N` is the control: the first step stays, the others come in
  an order drawn from N. A replay whose end is as near to DeePMD-kit's in that
  order says nothing about the training step. Of the displayed steps its report
  has only the first: at the others the two programs had different frames.
- The new `OUT_DIR` receives the requests and learning curves of the
  replay, omniMD's model, and `replay.json`: how far DeePMD-kit moved the
  parameters of every part of the model, how far omniMD's are from
  DeePMD-kit's afterwards, the errors of the steps DeePMD-kit displayed in
  both, and with `--test` the errors of both models on those frames
  (`omnimd-native-gpu-test`) and their ratios. The virial is among the errors
  of a step when the loss has it and the batch a label, and among those of
  the test when a frame of it has a label. The file of `--test` must have the
  type map of the model, which is checked before anything runs. `replay.json` is
  written before the test and again with it, so a test that fails leaves the rest.
- Every trained part of a model is compared: the embedding and fitting nets,
  and of a dpa1 model the type embedding, with its bias when
  `use_tebd_bias` makes that a parameter. A model with a descriptor or with
  numbers the script does not know is refused before anything runs.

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
import random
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


# Keys of a native model and of its descriptors whose numbers no training changes.
FIXED = {'version', 'atom_energy_bias', 'rcut', 'rcut_smth', 'sel', 'axis_neuron', 'normalization', 'attn_layer'}


def trained(section, keys, where):
    """The entries `keys` of a model or a descriptor. Other numbers must be of the fixed ones: a part
    this script does not know would be left out of the comparison without a word."""
    unknown = [key for key, value in section.items() if key not in keys and key not in FIXED and flat(value).size]
    if unknown:
        raise SystemExit(f'{where} has numbers this script does not know and would not compare: {", ".join(unknown)}')
    return [section[key] for key in keys]


def nets(part):
    """The embedding nets a descriptor trains. se_e3 has the net of a pair of neighbor types at
    both places of its table: once each. (DeePMD-kit holds a net for either order and uses one;
    the conversion writes the one it uses to both places, so none here stands still unused.)"""
    if part['kind'] not in ('se_e2_a', 'se_e2_r', 'se_e3'):
        raise SystemExit(f"a descriptor of the kind {part['kind']!r} here: this script does not know what it trains")
    table, = trained(part, ('embedding',), f"the {part['kind']} descriptor")
    if part['kind'] == 'se_e3':
        return [row[t:] for t, row in enumerate(table)]
    return table


def type_embedding(descriptor, net):
    """What a dpa1 descriptor trains of its type embedding: without `use_tebd_bias` the bias is no
    parameter, and zero in the file."""
    if descriptor['use_tebd_bias']:
        return net
    if any(flat(layer['bias']).any() for layer in net['layers']):
        raise SystemExit('the type embedding has a bias, but use_tebd_bias is false')
    return [{**layer, 'bias': None} for layer in net['layers']]


def parts(model):
    """The trained numbers of a native model by what they belong to."""
    descriptor, fitting = trained(model, ('descriptor', 'fitting'), 'the model')
    if descriptor['kind'] == 'dpa1':
        if descriptor['attn_layer'] != 0:
            raise SystemExit(f"attn_layer {descriptor['attn_layer']!r}: this script does not know attention layers")
        types, embedding = trained(descriptor, ('type_embedding', 'embedding'), 'the dpa1 descriptor')
        found = {'type embedding': flat(type_embedding(descriptor, types)),
                 'embedding nets of descriptor 0 (dpa1)': flat(embedding)}
    else:
        listed = trained(descriptor, ('list',), 'the hybrid')[0] if descriptor['kind'] == 'hybrid' else [descriptor]
        found = {f"embedding nets of descriptor {number} ({part['kind']})": flat(nets(part))
                 for number, part in enumerate(listed)}
    found['fitting nets'] = flat(fitting)
    return found


def same_parts(one, other, which):
    """Stops unless the two have the same parts with as many numbers."""
    sizes = [{name: values.size for name, values in found.items()} for found in (one, other)]
    if sizes[0] != sizes[1]:
        raise SystemExit(f'{which} do not have the same parts: {sizes[0]} against {sizes[1]}')


def untrained(model):
    """The numbers of a native model that no training changes, its own and those of its descriptors."""
    descriptor = model['descriptor']
    sections = (model, descriptor, *(descriptor.get('list') or []))
    return flat([[section.get(key) for key in sorted(FIXED)] for section in sections])


def changed(model, amount, seed):
    """`model` with every trained number times 1 + amount or 1 - amount, the sign drawn from `seed`.
    Equal nets stay equal: a table has the one net of a neighbor type (`type_one_side`) or of a pair of
    types (se_e3) at several places, and the trainer refuses one whose copies differ. A zero stays zero,
    so the bias of a type embedding that trains none does too."""
    parts(model)  # refuses what it does not know
    signs, seen = random.Random(seed), {}

    def change(value):
        if isinstance(value, dict):
            key = json.dumps(value)
            if key not in seen:
                seen[key] = {name: change(item) for name, item in value.items()}
            return seen[key]
        if isinstance(value, list):
            return [change(item) for item in value]
        if type(value) in (int, float):
            return value * (1.0 + (amount if signs.random() < 0.5 else -amount))
        return value

    def descriptor(section):
        if section['kind'] == 'hybrid':
            return {**section, 'list': [descriptor(part) for part in section['list']]}
        return {**section, **{key: change(section[key]) for key in ('type_embedding', 'embedding') if key in section}}
    return {**model, 'descriptor': descriptor(model['descriptor']), 'fitting': change(model['fitting'])}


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


def disordered(steps, seed):
    """The steps with the first one in its place and the others in an order drawn from `seed`."""
    others = [steps[1 + k] for k in first_epoch(len(steps) - 1, seed)]
    if others == steps[1:]:
        raise SystemExit(f'--wrong-order {seed}: the steps are the same in that order')
    return steps[:1] + others


def displayed(log, virial):
    """The errors in DeePMD-kit's log of the steps it displayed: the step (its batch N is step N - 1 here), the
    energy per atom, the force and, when the loss has a virial term, the virial per atom. That one is `nan` for a
    batch without a label, and None here."""
    rows = []
    for match in re.finditer(r'Batch\s+(\d+): trn: .*?rmse_e = ([0-9.eE+-]+), rmse_f = ([0-9.eE+-]+)'
                             r'(?:, rmse_v =\s+(nan|[0-9.eE+-]+))?', log):
        batch, energy, force, stress = match.groups()
        if virial and stress is None:
            raise SystemExit(f"the loss has a virial term, but DeePMD-kit's log has no rmse_v for batch {batch}")
        rows.append((int(batch) - 1, float(energy), float(force), None if stress in (None, 'nan') else float(stress)))
    if not rows or rows[0][0] != 0:
        raise SystemExit("DeePMD-kit's log has no line for its first batch")
    return rows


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
    parser.add_argument('--change-start', type=float, metavar='R',
                        help='start from the initial model with every trained number changed by this relative amount')
    parser.add_argument('--change-seed', type=int, metavar='N', help='the seed of the signs of these changes')
    parser.add_argument('--wrong-order', type=int, metavar='N',
                        help='control: the steps after the first in an order drawn from this seed')
    args = parser.parse_args()
    if (args.change_start is None) != (args.change_seed is None):
        raise SystemExit('--change-start and --change-seed go together')
    if args.change_start is not None and not 1e-15 <= args.change_start < 1:
        raise SystemExit(f'--change-start {args.change_start}: from 1e-15 (less is lost in rounding) to below 1')
    # The order the trainer's unit test pins (`frame_order_is_a_reproducible_permutation`).
    assert first_epoch(12, 5) == [7, 1, 8, 10, 6, 9, 0, 5, 11, 3, 4, 2]
    header, frames, with_virial = None, {}, set()
    with args.dataset.open(encoding='utf-8') as handle:
        for line in handle:
            record = json.loads(line)
            if record['kind'] == 'header':
                header = record
            elif record['kind'] == 'frame':
                frames[record['data']['id']] = line
                if record['data']['labels'].get('virial') is not None:
                    with_virial.add(record['data']['id'])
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
    if args.wrong_order is not None:
        steps = disordered(steps, args.wrong_order)

    # As in DeePMD-kit, a term of the loss needs both of its prefactors.
    virial = all(config['loss'].get(key, 0) != 0 for key in ('start_pref_v', 'limit_pref_v'))
    partly = [system for system, names in zip(systems, of_system) if 0 < len(with_virial.intersection(names)) < len(names)]
    if virial and partly:
        raise SystemExit(f'only some frames of {", ".join(partly)} have a virial: dataset_to_deepmd.py then writes none '
                         'for the system, and omniMD would train on those there are')
    logged = displayed((args.run / 'train.log').read_text(encoding='utf-8', errors='replace'), virial)
    # Both models are read before anything runs: a part this script does not know shows here.
    initial = json.loads(args.initial.read_text(encoding='utf-8'))
    final = json.loads((args.run / 'model.native.json').read_text(encoding='utf-8'))
    start, theirs = parts(initial), parts(final)
    same_parts(start, theirs, "DeePMD-kit's initial and trained models")
    fixed = untrained(initial), untrained(final)
    if fixed[0].size != fixed[1].size or not np.allclose(*fixed, rtol=1e-12, atol=0.0):
        raise SystemExit("DeePMD-kit's initial and trained models differ in numbers no training changes (normalization, energy "
                         'bias, cutoffs or sel): not of one request, or only one of them with --stat-all-frames')
    if args.test:
        if not args.test.is_file():
            raise SystemExit(f'--test: there is no file {args.test}')
        with args.test.open(encoding='utf-8') as handle:
            types = json.loads(handle.readline())['header']['type_map']
        if types != final['type_map']:
            raise SystemExit(f"--test: the file has the type map {types}, the model {final['type_map']}")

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
    if args.change_start is not None:
        model = out / 'start.native.json'
        model.write_text(json.dumps(changed(initial, args.change_start, args.change_seed)), encoding='utf-8')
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
                code = process.wait()
            else:
                # The snapshot of the end of the part: its model, then its optimizer state.
                while process.poll() is None and not written(state):
                    time.sleep(1.0)
                # Its own code if it has ended by itself; one that is stopped here has none that says anything.
                code = process.poll()
                if code is None:
                    code = 0
                    process.kill()
                    process.wait()
        # A trainer can fail after its snapshot too, and leaves its output, which it reserves at the start, empty.
        done = output if last == total else state
        if code != 0 or not done.exists():
            raise SystemExit(f'the trainer of steps {first} to {last} '
                             + (f'failed with code {code}: ' if code != 0 else f'left no {done.name}: ')
                             + (out / f'part-{number}.log').read_text(encoding='utf-8', errors='replace')[-1500:])
        if last < total:
            output.unlink(missing_ok=True)  # empty, or the model of a step past the part
        dataset.unlink()
        for line in (out / f'part-{number}.lcurve.out').read_text(encoding='utf-8').splitlines():
            fields = line.split()
            # (A stopped part has gone on for some steps past its end: those are not of the replay.)
            if fields and fields[0].isdigit() and int(fields[0]) < last:
                ours[int(fields[0])] = tuple(float(field) for field in fields[1:4])  # energy, force, virial
        if first == 0:
            for known, mine in zip(logged[0][1:], ours[0]):
                # DeePMD-kit prints three digits.
                if known is not None and abs(mine - known) > 6e-3 * abs(known):
                    raise SystemExit(f'the first step differs ({mine} against {known}): not the same initial model or frame')
        model = snapshot
        print(f'steps {first} to {last} of {total}', flush=True)

    # The displayed steps, with the virial where DeePMD-kit's log has its error. In a wrong order only the
    # first step has the same frames in both.
    kinds, shown = ('rmse_e_per_atom', 'rmse_f', 'rmse_v_per_atom'), []
    for step, *errors in logged:
        if step in ours and (step == 0 or args.wrong_order is None):
            row = {'step': step}
            for program, values in (('deepmd', errors), ('omnimd', ours[step])):
                row.update({f'{program}_{kind}': value for kind, value, known in zip(kinds, values, errors)
                            if known is not None})
            shown.append(row)

    omnimd = parts(json.loads((out / 'model.native.json').read_text(encoding='utf-8')))
    same_parts(theirs, omnimd, "DeePMD-kit's and omniMD's trained models")
    report = {'deepmd_run': args.run.as_posix(), 'record': record_file.as_posix(), 'steps': total,
              'batch_size': batch, 'steps_per_part': args.part, 'trainers_stopped_by_force': not args.share_card,
              'precision': args.precision, 'learning_rate': request['learning_rate'],
              'loss': request['loss'], 'start_changed_by': args.change_start, 'start_change_seed': args.change_seed,
              'wrong_order_seed': args.wrong_order, 'displayed_steps': shown, 'parameters': {}}
    for name, numbers_there in theirs.items():
        moved, apart = np.abs(numbers_there - start[name]), np.abs(numbers_there - omnimd[name])
        report['parameters'][name] = {'numbers': int(numbers_there.size), 'mean_change_by_deepmd': float(moved.mean()),
                                      'mean_difference': float(apart.mean()), 'largest_difference': float(apart.max())}
        print(f'{name}: DeePMD-kit moved {numbers_there.size} numbers by {moved.mean():.3e} on average; omniMD is '
              f'{apart.mean():.3e} away on average, {apart.max():.3e} at most')

    def in_brackets(row, program):
        return '(' + ', '.join(f"{row[f'{program}_{kind}']:.3g}" for kind in kinds if f'{program}_{kind}' in row) + ')'
    print('errors of the displayed steps (energy per atom, force, and virial per atom where logged), DeePMD-kit and omniMD: '
          + '; '.join(f"step {row['step']}: {in_brackets(row, 'deepmd')} {in_brackets(row, 'omnimd')}"
                      for row in (shown if len(shown) <= 6 else shown[:3] + shown[-3:])))

    def write_report():
        with (out / 'replay.json').open('w', encoding='utf-8', newline='\n') as handle:
            json.dump(report, handle, indent=1)
            handle.write('\n')
    write_report()
    if args.test:
        tester = args.release / 'omnimd-native-gpu-test'
        if not tester.exists():
            tester = tester.with_suffix('.exe')
        report['test'] = {'dataset': args.test.as_posix()}
        for name, path in (('deepmd', args.run / 'model.native.json'), ('omnimd', out / 'model.native.json')):
            tested = subprocess.run([str(tester), str(path), str(args.test)], capture_output=True, encoding='utf-8',
                                    errors='replace')
            if tested.returncode != 0:
                raise SystemExit(f'the test of {path} failed with code {tested.returncode} (replay.json has the rest): '
                                 + tested.stderr[-1500:])
            scored = json.loads(tested.stdout)
            scores = report['test'][name] = {key: scored['all'][key] for key in (
                'force_rmse', 'energy_rmse_per_atom', 'virial_rmse_per_atom', 'frames', 'virial_frames')}
            # The virial error is null when no frame has a label.
            print(f"{name}: test force RMSE {scores['force_rmse']:.6f} eV/A, "
                  f"energy RMSE {scores['energy_rmse_per_atom'] * 1e3:.4f} meV/atom"
                  + (f", virial RMSE {scores['virial_rmse_per_atom'] * 1e3:.4f} meV/atom "
                     f"({scores['virial_frames']} frames)" if scores['virial_frames'] else ''))
        ratios = report['test']['omnimd_over_deepmd'] = {
            key: report['test']['omnimd'][key] / report['test']['deepmd'][key] if report['test']['deepmd'][key] else None
            for key in ('force_rmse', 'energy_rmse_per_atom', 'virial_rmse_per_atom')}
        print('omniMD over DeePMD-kit: ' + ', '.join(f'{key} {ratio:.6f}' for key, ratio in ratios.items() if ratio is not None))
        write_report()


if __name__ == '__main__':
    sys.stdout.reconfigure(encoding='utf-8')
    main()
