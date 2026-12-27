"""Fixtures for DPA-1 without attention layers against DeePMD-kit itself.

Run in the DeePMD-kit image from `mlmd`:

    python native/tools/make_dpa1_fixture.py native/fixtures

Builds small dpa1 energy models (`attn_layer` 0, `tebd_input_mode` "concat",
zero means), each type with a normalization of its own, and converts them with
`convert_deepmd.py` to `dpa1-<name>-model.native.json`. Writes
`dpa1-deepmd-reference.json` with DeePMD's energy, forces and virial (PyTorch
backend, CPU, float64): for a periodic triclinic frame, for the same atoms
without a cell, for a pair, and for a pair out of reach of each other. `sel`
holds every neighbor of the frames, except in `tight`, whose 9 slots are fewer
than the neighbors, so that DeePMD keeps the 9 nearest of any type. Two models
are kept as DeePMD wrote them too, `dpa1-<name>-deepmd-3.1.3.yaml`, for the
tests of the converter.
"""
import json
import os
import subprocess
import sys
import tempfile
from copy import deepcopy
from pathlib import Path

os.environ.setdefault('CUDA_VISIBLE_DEVICES', '-1')
import numpy as np  # noqa: E402
import deepmd  # noqa: E402
from deepmd.dpmodel.descriptor.dpa1 import DescrptDPA1  # noqa: E402
from deepmd.dpmodel.fitting.ener_fitting import EnergyFittingNet  # noqa: E402
from deepmd.dpmodel.model.ener_model import EnergyModel  # noqa: E402
from deepmd.dpmodel.utils.serialization import save_dp_model  # noqa: E402
from deepmd.infer import DeepPot  # noqa: E402
from deepmd.pt.utils.serialization import deserialize_to_file  # noqa: E402

RCUT, SMTH, SEED = 4.0, 0.5, 20261227
# name: types, slots (None: room for all), neuron, axis_neuron, tebd_dim, type_one_side,
# concat_output_tebd, use_tebd_bias, neurons of the fitting net and its resnet_dt.
MODELS = {
    'two-side': (2, None, [4, 8, 16], 4, 8, False, True, False, [12, 12], True),
    'one-side': (3, None, [6, 12], 3, 4, True, False, True, [10, 10], True),
    # A first layer as wide as its inputs (9 and 80), in both nets. Large, so it is
    # not written; it is here because the types of the atoms are drawn model by model.
    'residual': (4, None, [9, 18], 4, 8, True, True, False, [80, 80], True),
    'tight': (3, 9, [4, 8], 4, 8, False, True, False, [12, 12], False),
    # A first layer twice as wide as its inputs (5 and 44), in both nets, with timesteps.
    'doubling': (4, None, [10, 20], 2, 4, True, True, False, [88, 88], True),
}


def build(name, sel):
    ntypes, _, neuron, axis, tebd, one_side, output, bias, fitting_neuron, timestep = MODELS[name]
    types = ['O', 'H', 'Ca', 'P'][:ntypes]
    seed = SEED + 17 * list(MODELS).index(name)
    descriptor_config = dict(rcut=RCUT, rcut_smth=SMTH, sel=sel, neuron=neuron, axis_neuron=axis,
                             tebd_dim=tebd, tebd_input_mode='concat', set_davg_zero=True, attn_layer=0,
                             type_one_side=one_side, concat_output_tebd=output, use_tebd_bias=bias,
                             resnet_dt=name == 'doubling', precision='float64', seed=seed)
    fitting_config = dict(neuron=fitting_neuron, resnet_dt=timestep, precision='float64', seed=seed + 1)
    descriptor = DescrptDPA1(ntypes=ntypes, type_map=types, **descriptor_config)
    std = np.array(descriptor.se_atten.stddev)
    for t in range(ntypes):
        std[t, :, 0], std[t, :, 1:] = 0.30 - 0.03 * t, 0.17 + 0.02 * t
    descriptor.se_atten.stddev = std
    fitting = EnergyFittingNet(ntypes=ntypes, dim_descrpt=descriptor.get_dim_out(), mixed_types=True,
                               type_map=types, **fitting_config)
    fitting.bias_atom_e[:] = -np.arange(1, ntypes + 1).reshape(-1, 1) * 1.25
    model = EnergyModel(descriptor=descriptor, fitting=fitting, type_map=types)
    definition = {'type': 'standard', 'type_map': types,
                  'descriptor': {'type': 'dpa1', **descriptor_config},
                  'fitting_net': {'type': 'ener', **fitting_config}}
    return types, {'model': model.serialize(), 'model_def_script': definition}


def main():
    out = Path(sys.argv[1])
    rng = np.random.default_rng(SEED)
    lattice = np.array([[7.0, 0.0, 0.0], [0.9, 6.6, 0.0], [-0.5, 0.4, 6.8]])
    points = np.stack(np.meshgrid(*[np.arange(3) / 3] * 3, indexing='ij'), -1).reshape(-1, 3)
    coords = (points + rng.uniform(-0.1, 0.1, points.shape) / 3) @ lattice
    shifts = np.array([[i, j, k] for i in range(-2, 3) for j in range(-2, 3) for k in range(-2, 3)]) @ lattice
    counts = [int((np.linalg.norm(coords[None] + shifts[:, None] - c, axis=-1) < RCUT).sum()) - 1 for c in coords]
    pair = np.array([[0.0, 0.0, 0.0], [1.1, 0.3, -0.2]])
    cases = []
    with tempfile.TemporaryDirectory() as tmp:
        for name, spec in MODELS.items():
            sel = spec[1] or max(counts) + 3
            types, data = build(name, sel)
            atype = rng.permutation(np.arange(len(coords)) % len(types))
            if name == 'residual':
                continue
            stem = Path(tmp) / name
            save_dp_model(str(stem.with_suffix('.dp')), deepcopy(data))
            deserialize_to_file(str(stem.with_suffix('.pth')), deepcopy(data))
            if name in ('one-side', 'two-side'):
                save_dp_model(str(out / f'dpa1-{name}-deepmd-3.1.3.yaml'), deepcopy(data))
            target = out / f'dpa1-{name}-model.native.json'
            target.unlink(missing_ok=True)
            subprocess.run([sys.executable, str(Path(__file__).with_name('convert_deepmd.py')),
                            str(stem.with_suffix('.dp')), str(target),
                            '--units', 'EvAngstrom', '--geometry', 'dpmodel'], check=True)
            pot = DeepPot(str(stem.with_suffix('.pth')))
            frames = [(coords, lattice, atype), (coords, None, atype)]
            if name != 'tight':
                frames += [(pair, None, np.array([0, 1])), (pair * 9, None, np.array([1, 0]))]
            for positions, cell, kinds in frames:
                energy, forces, virial = pot.eval(positions.reshape(1, -1),
                                                  None if cell is None else cell.reshape(1, 9),
                                                  kinds.tolist())
                cases.append(case(target.name, sel, positions, [types[t] for t in kinds], cell,
                                  energy.ravel()[0], forces.reshape(-1, 3), virial.reshape(3, 3)))
                print(target.name, 'periodic' if cell is not None else 'open', len(positions), 'atoms, energy',
                      cases[-1]['energy'], 'largest force', float(np.abs(forces).max()))
    write(out, deepmd.__version__, [min(counts), max(counts)], cases)


def case(model, sel, positions, species, cell, energy, forces, virial):
    rows = lambda a: [[float(x) for x in row] for row in a]
    return {'model': model, 'sel': int(sel),
            'frame': {'positions': rows(positions), 'species': list(species),
                      'cell': None if cell is None else rows(cell), 'units': 'EvAngstrom'},
            'energy': float(energy), 'forces': rows(forces), 'virial': rows(virial)}


def write(out, version, counts, cases):
    reference = {'deepmd_version': version, 'rcut': RCUT, 'neighbor_counts_periodic': counts, 'cases': cases}
    (out / 'dpa1-deepmd-reference.json').write_text(json.dumps(reference, indent=1) + '\n', newline='\n')


if __name__ == '__main__':
    main()
