"""Compare the gradient of the first training step with DeePMD-kit's, array by array (needs numpy).

    python bench/step_one_gradient.py moments RUN/model.ckpt-1.pt RUN/moments.npz    (DeePMD-kit image, no card)
    python bench/step_one_gradient.py request RUN DATASET.jsonl OUT_DIR              (host)
    omnimd-native-gpu-train OUT_DIR/request.json                                     (host, on the card)
    python bench/step_one_gradient.py compare RUN/moments.npz OUT_DIR                (host)

The check before a replay (`deepmd_replay.py`): both programs take one step from
the same model on the same frames. After one step Adam's first moment is a tenth of
the gradient in both programs, and both write it.

- `RUN` is what `deepmd_train.py` left of a run of one step with both learning
  rates at 1e-30, made with `SAMPLER_RECORD=1`: its `model.native.json` is the
  model the gradient was taken at, and `Sample_rank_0.txt` names the frames.
- `moments` reads the first moments of its checkpoint and writes them under the
  names of the parameters. A checkpoint only numbers them, so DeePMD-kit builds
  the model again from the settings in the checkpoint and gives the names in the
  order its optimizer had them.
- `request` writes `OUT_DIR/request.json` for omniMD and a dataset that has the
  frames of that step only. The run has two steps, because the trainer writes no
  snapshot after its last one. For this comparison only, omniMD gets the prefactors
  of the loss as DeePMD-kit 3.1.3 has them: rounded to float32 (0.02 is
  0.019999999552965164 there), which alone would make a difference of 2.2e-8.
- `compare` holds every array to 1e-9 of the largest entry of DeePMD-kit's. It
  writes `OUT_DIR/gradient.json`, prints a line for every array, and returns 1 if
  an array is further off, is in one program only, has another shape, or is zero
  in one program only; also if every array is zero.

It knows dpa1 without attention layers and se_e2_a. Of a dpa1 model the bias of the
type embedding is an array only with `use_tebd_bias`.
"""
import argparse
import hashlib
import json
import math
import os
import struct
import sys
from copy import deepcopy
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import deepmd_replay as replay

BAR = 1e-9
SAME, BOTH_ZERO = 'the same', 'zero in both programs'


def first_moments(parameters, optimizer):
    """Adam's first moments after one step, by name. `parameters` are the (name, shape) of what DeePMD-kit's
    optimizer was given, in its order. One without a moment never had a gradient: it is left out."""
    numbers = [number for group in optimizer['param_groups'] for number in group['params']]
    if numbers != list(range(len(parameters))):
        raise SystemExit(f'the optimizer has {len(numbers)} parameters and the model {len(parameters)}, or in another order')
    found = {}
    for number, (name, shape) in enumerate(parameters):
        if number not in optimizer['state']:
            continue
        state = optimizer['state'][number]
        moment = np.asarray(state['exp_avg'])
        if float(state['step']) != 1:
            raise SystemExit(f"{name}: the checkpoint is of step {float(state['step']):g}, not of step 1")
        if moment.shape != tuple(shape) or moment.dtype != np.float64:
            raise SystemExit(f'{name}: a moment of {moment.dtype} {moment.shape} for a parameter {tuple(shape)}: '
                             'both nets must be of float64')
        found[name.removeprefix('model.Default.')] = moment
    return found


def moments(args):
    os.environ['CUDA_VISIBLE_DEVICES'] = '-1'  # before torch is imported
    import torch
    from deepmd.pt.model.model import get_model
    from deepmd.pt.train.wrapper import ModelWrapper
    saved = torch.load(args.checkpoint, map_location='cpu', weights_only=True)
    wrapper = ModelWrapper(get_model(deepcopy(saved['model']['_extra_state']['model_params'])))
    wrapper.load_state_dict(saved['model'])  # refuses other names or shapes
    parameters = [(name, tuple(value.shape)) for name, value in wrapper.named_parameters()]
    found = first_moments(parameters, saved['optimizer'])
    with args.output.open('xb') as handle:
        np.savez(handle, **found)
    without = [f'{name} {shape}' for name, shape in parameters if name.removeprefix('model.Default.') not in found]
    print(f"{len(found)} arrays; without a moment: {', '.join(without) or 'none'}")


def request(args):
    config = json.loads((args.run / 'input.json').read_text(encoding='utf-8'))
    training = config['training']
    rate = config['learning_rate']  # DeePMD-kit does not go below stop_lr, not even in the first step
    if training['numb_steps'] != 1 or max(rate['start_lr'], rate['stop_lr']) > 1e-30:
        raise SystemExit('the run must have one step and both learning rates at 1e-30: its model is then the one before the step')
    record = args.run / 'Sample_rank_0.txt'
    if not record.exists():
        raise SystemExit(f'{record} is missing: make the run with SAMPLER_RECORD=1')
    header, frames = None, {}
    with args.dataset.open(encoding='utf-8') as handle:
        for line in map(json.loads, handle):
            if line['kind'] == 'header':
                header = line
            elif line['kind'] == 'frame':
                frames[line['data']['id']] = line['data']
    # Systems and frames are numbered as in `deepmd_replay.py`.
    systems = sorted({name.split('/')[0] for name in frames})
    listed = [Path(path).name for path in training['training_data']['systems']]
    if listed != systems:
        raise SystemExit(f'the run has the systems {listed}, the dataset {systems}: not the same data or order')
    of_system = [[name for name in frames if name.split('/')[0] == system] for system in systems]
    steps = replay.recorded_batches(record.read_text(encoding='utf-8'), of_system, training['training_data']['batch_size'])
    if len(steps) != 1:
        raise SystemExit(f'{record} has {len(steps)} steps, not one')
    # Each frame once, also of a short batch. The trainer visits all of them in step 1, in whatever order.
    names = list(dict.fromkeys(steps[0]))

    args.out_dir.mkdir(parents=True, exist_ok=False)
    out = args.out_dir.resolve()
    with (out / 'step-1.jsonl').open('w', encoding='utf-8', newline='\n') as handle:
        for line in (header, *({'kind': 'frame', 'data': {**frames[name], 'index': index}} for index, name in enumerate(names)),
                     {'kind': 'completed', 'frames': len(names), 'source_sha256': {}}):
            handle.write(json.dumps(line) + '\n')
    body = {'model': (args.run / 'model.native.json').resolve().as_posix(), 'dataset': (out / 'step-1.jsonl').as_posix(),
            'output': (out / 'model.native.json').as_posix(), 'precision': 'float64',
            # A constant rate: the prefactors of step 1 are those of the start, and the gradient does not depend on it.
            'learning_rate': {'start_lr': 1e-10, 'stop_lr': 1e-10, 'decay_steps': 1},
            # 0.02 is the default of both programs: left out, omniMD would take it unrounded.
            'loss': {key: float(np.float32(value)) for key, value in {'start_pref_e': 0.02, **config['loss']}.items()
                     if key != 'type'},
            'training': {'numb_steps': 2, 'batch_size': len(names), 'save_freq': 1, 'disp_freq': 1,
                         'disp_file': (out / 'lcurve.out').as_posix()}}
    (out / 'request.json').write_text(json.dumps(body, indent=1) + '\n', encoding='utf-8')
    print(f"{out / 'request.json'}: {', '.join(names)}")


def arrays(model):
    """DeePMD-kit's name and the shape of every array omniMD trains of a native model, in the order of its parameters
    (`GpuTrainer::parameters`). In both programs a matrix is [input][output] and stands row by row."""
    replay.parts(model)  # refuses numbers it does not know, and attention layers
    descriptor, found = model['descriptor'], []

    def add(net, place, bias=True):
        for number, layer in enumerate(net['layers']):
            name = f'atomic_model.{place}.layers.{number}'
            found.append((f'{name}.matrix', (len(layer['weights']), len(layer['weights'][0]))))
            if bias:
                found.append((f'{name}.bias', (len(layer['bias']),)))
            if layer['timestep'] is not None:
                found.append((f'{name}.idt', (len(layer['timestep']),)))
    if descriptor['kind'] == 'dpa1':
        add(descriptor['type_embedding'], 'descriptor.type_embedding.embedding.embedding_net', descriptor['use_tebd_bias'])
        add(descriptor['embedding'], 'descriptor.se_atten.filter_layers.networks.0')
        add(model['fitting'], 'fitting_net.filter_layers.networks.0')
    elif descriptor['kind'] == 'se_e2_a':
        # The table is [center][neighbor]; DeePMD-kit counts the center first, and with `type_one_side` has one net
        # for every neighbor type, which the table repeats.
        table, one_side = descriptor['embedding'], descriptor.get('type_one_side', False)
        for center, row in enumerate(table[:1] if one_side else table):
            for neighbor, net in enumerate(row):
                add(net, f'descriptor.sea.filter_layers.networks.{neighbor if one_side else center + len(table) * neighbor}')
        for kind, net in enumerate(model['fitting']):
            add(net, f'fitting_net.filter_layers.networks.{kind}')
    else:
        raise SystemExit(f"the names of DeePMD-kit's arrays are not known here for {descriptor['kind']!r}")
    return found


def first_moment(raw, model):
    """The first moments in the bytes of an optimizer state of omniMD: magic, step, count, the SHA-256 of the model
    file it was written with, the first and the second moments, the SHA-256 of all that."""
    if raw[:8] != b'OMDADAM2':
        raise SystemExit('not an optimizer state of the second version (OMDADAM2)')
    if len(raw) < 88 or hashlib.sha256(raw[:-32]).digest() != raw[-32:]:
        raise SystemExit('the optimizer state is damaged or incomplete')
    step, count = struct.unpack('<QQ', raw[8:24])
    if len(raw) != 88 + 16 * count or step != 1:
        raise SystemExit(f'an optimizer state of step {step} with {count} numbers in {len(raw)} bytes: not that of step 1')
    if raw[24:56] != hashlib.sha256(model).digest():
        raise SystemExit('the optimizer state belongs to another model file')
    return np.frombuffer(raw, '<f8', count, 56)


def compared(expected, mine, theirs):
    """A row for every array of either program. `expected` is what `arrays` gives and `mine` all of omniMD's numbers."""
    if sum(math.prod(shape) for _, shape in expected) != mine.size:
        raise SystemExit(f'the model has another number of parameters than the {mine.size} of its optimizer state')
    rows, end = [], 0
    for name, shape in expected:
        begin, end = end, end + math.prod(shape)
        ours, known = mine[begin:end].reshape(shape), theirs.get(name)
        row = {'array': name, 'shape': list(shape), 'largest_omnimd': float(np.abs(ours).max())}
        if known is None:
            verdict = "not in DeePMD-kit's file"
        elif known.shape != shape:
            verdict = f"DeePMD-kit's has the shape {list(known.shape)}"
        else:
            row['largest_deepmd'] = float(np.abs(known).max())
            if known.any() and ours.any():
                row['difference_over_largest'] = float(np.abs(ours - known).max() / row['largest_deepmd'])
                verdict = SAME if row['difference_over_largest'] <= BAR else 'DIFFERENT'
            else:
                verdict = 'zero in one program only' if known.any() or ours.any() else BOTH_ZERO
        rows.append({**row, 'verdict': verdict})
    for name in sorted(theirs.keys() - {name for name, _ in expected}):
        rows.append({'array': name, 'shape': list(theirs[name].shape), 'verdict': "not in omniMD's model"})
    return rows


def compare(args):
    body = json.loads((args.out_dir / 'request.json').read_text(encoding='utf-8'))
    snapshot = Path(f"{body['output']}.step-1")
    model = snapshot.read_bytes()
    mine = first_moment(Path(f'{snapshot}.adam').read_bytes(), model)
    with np.load(args.moments) as saved:
        theirs = {name: saved[name] for name in saved.files}
    rows = compared(arrays(json.loads(model)), mine, theirs)
    verdicts = {row['verdict'] for row in rows}
    passed = SAME in verdicts and verdicts <= {SAME, BOTH_ZERO}
    with (args.out_dir / 'gradient.json').open('x', encoding='utf-8', newline='\n') as handle:
        json.dump({'passed': passed, 'bar': BAR, 'moments': args.moments.as_posix(), 'loss': body['loss'], 'arrays': rows},
                  handle, indent=1)
        handle.write('\n')
    for row in rows:
        off = f"{row['difference_over_largest']:.1e}" if 'difference_over_largest' in row else '-'
        print(f"{off:>8}  {row['array']} {row['shape']}: {row['verdict']}")
    print('passed' if passed else 'FAILED')
    return 0 if passed else 1


def main(arguments=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest='command', required=True)
    for run, names in ((moments, ('checkpoint', 'output')), (request, ('run', 'dataset', 'out_dir')),
                       (compare, ('moments', 'out_dir'))):
        command = commands.add_parser(run.__name__)
        command.set_defaults(function=run)
        for name in names:
            command.add_argument(name, type=Path)
    args = parser.parse_args(arguments)
    return args.function(args)


if __name__ == '__main__':
    sys.exit(main())
