"""Train DeePMD-kit on an omniMD training request (run in the DeePMD-kit image).

    python bench/deepmd_train.py REQUEST.json SYSTEMS_DIR OUT_DIR [--stat-all-frames]

`REQUEST.json` is a request of `omnimd-native-gpu-train` whose `model` is the
`model` section of a DeePMD input script, and `SYSTEMS_DIR` holds the
request's training frames as DeePMD npy systems (`dataset_to_deepmd.py`
writes them from its dataset). The `model`, `learning_rate` and `loss`
sections and the number of steps, the batch size, the seed and the display
interval go into a DeePMD input script unchanged, so both trainers run the
same settings. The request's `precision` becomes the precision of DeePMD's
networks (of every descriptor of a hybrid); note that omniMD's `float32`
keeps float64 parameters under float32 networks, which DeePMD-kit has no
counterpart of.

DeePMD-kit takes the statistics of the input and the energy bias from 10
batches of every system, omniMD from all frames. `--stat-all-frames` writes a
`data_stat_nbatch` into the model section that covers every frame. A run and
the one-step run that gives its initial model need the same choice.

A `dpa1` descriptor (also called `se_atten`) must say `"attn_layer": 0`:
left out, DeePMD-kit takes two attention layers, which omniMD has not. Its
`sel` must be one integer, the slots for neighbors of any type. Options that the
conversion would refuse after the training (`tebd_input_mode` other than
`"concat"`, `stripped_type_embedding`, `use_econf_tebd`, `set_davg_zero` false,
`exclude_types`) are refused before it.

A new `OUT_DIR` receives `input.json`, what `dp --pt train` and `dp --pt
freeze` leave (`train.log`, `lcurve.out`, checkpoints, `graph.pth`),
`model.native.json` (the trained model converted for omniMD, to be scored
by `omnimd-native-gpu-test` like omniMD's own) and `summary.json`: the
trainer's own `average training time` per batch and the wall time of
`dp --pt train` from start to exit.
"""
import argparse
import json
import re
import subprocess
import sys
import time
from pathlib import Path

import numpy as np


def most_frames(systems):
    """The frames of the largest system, counted as DeePMD-kit does: the rows of every set's `coord.npy`."""
    def frames(system):
        shapes = [np.load(path, mmap_mode='r').shape for path in Path(system).glob('set.*/coord.npy')]
        return sum(shape[0] if len(shape) > 1 else 1 for shape in shapes)
    return max(frames(system) for system in systems)


def check_dpa1(descriptor):
    """Refuses what DeePMD-kit would train, but not as the request seems to say or as omniMD can."""
    layers, sel = descriptor.get('attn_layer'), descriptor.get('sel')
    if type(layers) is not int or layers != 0:
        raise SystemExit(f'dpa1 with attn_layer {"left out" if layers is None else layers}: write "attn_layer": 0. '
                         "DeePMD-kit's default is 2, and omniMD has no attention layers")
    if type(sel) is not int:
        raise SystemExit(f'dpa1 with sel {"left out" if sel is None else sel}: it must be one integer, the slots for '
                         'neighbors of any type (of a list DeePMD-kit takes the first entry only)')
    # What convert_deepmd.py takes. These are DeePMD-kit's defaults too, so a key may be left out.
    for key, taken in (('tebd_input_mode', ('concat',)), ('stripped_type_embedding', (None, False)),
                       ('use_econf_tebd', (False,)), ('set_davg_zero', (True,)), ('exclude_types', ([],)),
                       ('env_protection', (0.0,))):
        if descriptor.get(key, taken[0]) not in taken:
            raise SystemExit(f'dpa1 with {key} {json.dumps(descriptor[key])}: omniMD takes only {json.dumps(taken[-1])}')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('request', type=Path)
    parser.add_argument('systems', type=Path)
    parser.add_argument('out_dir', type=Path)
    parser.add_argument('--stat-all-frames', action='store_true',
                        help='statistics and energy bias over every frame (default: what the request says, or 10 batches a system)')
    args = parser.parse_args()
    request = json.loads(args.request.read_text(encoding='utf-8'))
    model = request['model']
    if not isinstance(model, dict):
        raise SystemExit('the request must carry a model section, not the path of a model to continue from')
    systems = sorted(p.resolve().as_posix() for p in args.systems.iterdir() if (p / 'type.raw').is_file())
    if not systems:
        raise SystemExit(f'no DeePMD systems under {args.systems}')
    precision = request.get('precision', 'float64')
    model = json.loads(json.dumps(model))
    # The precision is a key of a descriptor: of a hybrid, of every one in its list.
    descriptor = model['descriptor']
    for part in descriptor['list'] if descriptor.get('type') == 'hybrid' else [descriptor]:
        if part.get('type') in ('dpa1', 'se_atten'):
            check_dpa1(part)
        part['precision'] = precision
    model['fitting_net']['precision'] = precision
    if args.stat_all_frames:
        if 'data_stat_nbatch' in model:
            raise SystemExit('--stat-all-frames: the request has a data_stat_nbatch of its own')
        # DeePMD-kit's help calls this a number of frames, but it counts batches of each system, and stops at the
        # last one there is (`make_stat_input`). As many batches as frames cover them all at any batch size.
        model['data_stat_nbatch'] = most_frames(systems)
    training = request['training']
    steps = training['numb_steps']
    config = {
        'model': model,
        'learning_rate': {'type': 'exp', **request['learning_rate']},
        'loss': {'type': 'ener', **request['loss']},
        'training': {
            'training_data': {'systems': systems, 'batch_size': training.get('batch_size', 1)},
            'numb_steps': steps, 'seed': training.get('seed', 0), 'disp_file': 'lcurve.out',
            'disp_freq': training.get('disp_freq', 100), 'save_freq': training.get('save_freq', steps),
        },
    }
    args.out_dir.mkdir(parents=True, exist_ok=False)
    out = args.out_dir.resolve()
    (out / 'input.json').write_text(json.dumps(config, indent=1) + '\n', encoding='utf-8')

    started = time.time()
    with (out / 'train.log').open('w', encoding='utf-8') as log:
        code = subprocess.run(['dp', '--pt', 'train', 'input.json'], cwd=out, stdout=log,
                              stderr=subprocess.STDOUT).returncode
    wall = time.time() - started
    text = (out / 'train.log').read_text(encoding='utf-8', errors='replace')
    if code != 0:
        raise SystemExit('dp --pt train failed:\n' + text[-2000:])
    timing = re.search(r'average training time: ([0-9.eE+-]+) s/batch(?: \((\d+) batches excluded\))?', text)
    subprocess.run(['dp', '--pt', 'freeze', '-o', 'graph.pth'], cwd=out, check=True, capture_output=True)
    subprocess.run(['dp', 'convert-backend', 'graph.pth', 'model.dp'], cwd=out, check=True, capture_output=True)
    converter = Path(__file__).resolve().parent.parent / 'native' / 'tools' / 'convert_deepmd.py'
    subprocess.run([sys.executable, str(converter), str(out / 'model.dp'), str(out / 'model.native.json'),
                    '--units', 'EvAngstrom', '--geometry', 'dpmodel'], check=True)
    (out / 'model.dp').unlink()

    import deepmd
    curve = [line for line in (out / 'lcurve.out').read_text().splitlines() if line and not line.startswith('#')]
    summary = {
        'deepmd_version': deepmd.__version__, 'steps': steps, 'systems': len(systems), 'precision': precision,
        'average_training_time_s_per_batch': float(timing.group(1)) if timing else None,
        'batches_excluded_from_that_average': int(timing.group(2) or 0) if timing else None,
        'steps_per_second': 1.0 / float(timing.group(1)) if timing else None,
        'train_wall_seconds': wall, 'steps_per_wall_second': steps / wall,
        'last_curve_line': curve[-1].split() if curve else None,
    }
    (out / 'summary.json').write_text(json.dumps(summary, indent=1) + '\n', encoding='utf-8')
    print(json.dumps(summary))


if __name__ == '__main__':
    main()
