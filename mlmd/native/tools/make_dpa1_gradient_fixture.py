"""DeePMD-kit's parameter gradients for `tests/dpa1_gradient.rs`.

Run in the DeePMD-kit image from `mlmd`:

    python native/tools/make_dpa1_gradient_fixture.py native/fixtures

Reads the frames and the labels of `dpa1-gradient-deepmd-reference.json`,
builds the models of `make_dpa1_fixture.py` again and writes the file with the
loss and the gradients that PyTorch has for them (CPU, float64). The labels
are the values of the model plus fixed random numbers. The loss is written out
here, without DeePMD-kit's loss class, so that a test can repeat it:

    a (dE/N)^2 + b mean(dF^2) + c mean((dV/N)^2)

with the weights of the file, for a frame of N atoms.
"""
import json
import sys
from pathlib import Path

from make_dpa1_fixture import build  # first: it hides the GPU
import numpy as np
import torch
import deepmd
from deepmd.pt.model.model import get_model  # noqa: F401  (registers the models)
from deepmd.pt.model.model.model import BaseModel


def gradient(case, sel, weights):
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


def main():
    path = Path(sys.argv[1]) / 'dpa1-gradient-deepmd-reference.json'
    torch.set_default_dtype(torch.float64)
    old = json.loads(path.read_text())
    models = json.loads((path.parent / 'dpa1-deepmd-reference.json').read_text())
    sel = {case['model']: case['sel'] for case in models['cases']}
    cases = []
    for case in old['cases']:
        cases.append(gradient(case, sel[case['model']], old['weights']))
        far = [np.abs(np.array(cases[-1]['gradient'][k]) - np.array(v)).max() / np.abs(np.array(v)).max()
               for k, v in case['gradient'].items()]
        print(case['model'], 'against the file before:', f'{max(far):.1e} relative')
    head = {'deepmd_version': deepmd.__version__, 'weights': old['weights']}
    text = json.dumps(head)[:-1] + ', "cases": [\n' + ',\n'.join(json.dumps(c) for c in cases) + '\n]}\n'
    path.write_text(text, newline='\n')


if __name__ == '__main__':
    main()
