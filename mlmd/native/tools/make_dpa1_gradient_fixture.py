"""DeePMD-kit's parameter gradients for `tests/dpa1_gradient.rs` and `tests/gpu_dpa1.rs`.

Run in the DeePMD-kit image from `mlmd`:

    python native/tools/make_dpa1_gradient_fixture.py native/fixtures NEW.json [OLD]

Reads two files of the folder: the frames, the labels and the weights of OLD,
which is `dpa1-gradient-deepmd-reference.json` if left out (the other one is
`dpa1-cut-gradient-deepmd-reference.json`, whose atoms have more neighbors than
slots), and the slots of every model from `dpa1-deepmd-reference.json`. Builds
the models of `make_dpa1_fixture.py` again and writes NEW.json, the first file
with the loss and the gradients that PyTorch has for them (CPU, float64). It
overwrites nothing. The labels are the values of the model plus fixed random
numbers. The loss is written out here, without DeePMD-kit's loss class, so that
a test can repeat it:

    a (dE/N)^2 + b mean(dF^2) + c mean((dV/N)^2)

with the weights of the file, for a frame of N atoms.

Then it compares the two files and ends with 1 if they differ: another version
of DeePMD-kit, other names or shapes of the arrays, a number that is not
finite, a loss further off than 1e-13 relative, or a gradient further off than
1e-13 of the largest entry of its array.
"""
import json
import sys
from pathlib import Path

import numpy as np

BAR = 1e-13


def gradient(case, sel, weights):
    # First of these imports: it hides the GPU.
    from make_dpa1_fixture import build
    import torch
    from deepmd.pt.model.model.model import BaseModel

    torch.set_default_dtype(torch.float64)
    name = case['model'].removeprefix('dpa1-').removesuffix('-model.native.json')
    types, data = build(name, sel)
    model = BaseModel.deserialize(data['model'])
    model.train()
    frame, labels = case['frame'], case['labels']
    atoms = len(frame['species'])
    coords = torch.tensor(frame['positions']).reshape(1, atoms, 3).requires_grad_(True)
    atype = torch.tensor([types.index(s) for s in frame['species']]).reshape(1, atoms)
    box = None if frame['cell'] is None else torch.tensor(frame['cell']).reshape(1, 9)
    result = model(coords, atype, box)
    energy = (result['energy'].reshape(()) - labels['energy']) / atoms
    forces = result['force'].reshape(atoms, 3) - torch.tensor(labels['forces'])
    virial = (result['virial'].reshape(3, 3) - torch.tensor(labels['virial'])) / atoms
    loss = (weights['energy'] * energy ** 2 + weights['force'] * (forces ** 2).mean()
            + weights['virial'] * (virial ** 2).mean())
    model.zero_grad()
    loss.backward()
    gradients = {k: p.grad.tolist() for k, p in model.named_parameters() if p.grad is not None}
    return {**case, 'loss': float(loss.detach()), 'gradient': gradients}


def differences(new, old):
    """What is wrong with `new`, as text, and the largest differences of a loss and of a gradient."""
    wrong, worst = [], {'loss': 0.0, 'gradient': 0.0}
    for key in ('deepmd_version', 'weights'):
        if new[key] != old[key]:
            wrong.append(f'{key}: {new[key]} and {old[key]}')
    if len(new['cases']) != len(old['cases']):
        wrong.append(f"{len(new['cases'])} and {len(old['cases'])} cases")
    for i, (a, b) in enumerate(zip(new['cases'], old['cases'])):
        name = f"case {i}, {b['model']}"
        for key in ('model', 'frame', 'labels'):
            if a[key] != b[key]:
                wrong.append(f'{name}: another {key}')
        pairs = [('loss', 'loss', a['loss'], b['loss'])]
        for array in sorted(a['gradient'].keys() | b['gradient'].keys()):
            if array in a['gradient'] and array in b['gradient']:
                pairs.append(('gradient', array, a['gradient'][array], b['gradient'][array]))
            else:
                wrong.append(f'{name}: {array} in one file only')
        for kind, array, x, y in pairs:
            x, y = np.array(x, dtype=float), np.array(y, dtype=float)
            if x.shape != y.shape:
                wrong.append(f'{name}: {array} has the shapes {x.shape} and {y.shape}')
            elif not (np.isfinite(x).all() and np.isfinite(y).all()):
                wrong.append(f'{name}: {array} is not finite')
            else:
                off = np.abs(x - y).max()
                off = float(off / np.abs(y).max()) if off else 0.0
                worst[kind] = max(worst[kind], off)
                if not off <= BAR:
                    wrong.append(f'{name}: {array} is off by {off:.1e}')
    return wrong, worst


def main():
    folder, path = Path(sys.argv[1]), Path(sys.argv[2])
    if path.exists():
        sys.exit(f'{path} exists')
    given = sys.argv[3] if len(sys.argv) > 3 else 'dpa1-gradient-deepmd-reference.json'
    old = json.loads((folder / given).read_text())
    models = json.loads((folder / 'dpa1-deepmd-reference.json').read_text())
    sel = {case['model']: case['sel'] for case in models['cases']}
    cases = [gradient(case, sel[case['model']], old['weights']) for case in old['cases']]
    import deepmd
    new = {'deepmd_version': deepmd.__version__, 'weights': old['weights'], 'cases': cases}
    head = json.dumps({k: v for k, v in new.items() if k != 'cases'})
    text = head[:-1] + ', "cases": [\n' + ',\n'.join(json.dumps(c) for c in cases) + '\n]}\n'
    path.write_text(text, newline='\n')
    wrong, worst = differences(new, old)
    print(f"{len(cases)} cases; largest differences: loss {worst['loss']:.1e}, gradient {worst['gradient']:.1e}")
    for line in wrong:
        print('DIFFERENT:', line)
    sys.exit(1 if wrong else 0)


if __name__ == '__main__':
    main()
