"""Fixture for the export to DeePMD-kit: a file that DeePMD-kit itself wrote.

Run in the DeePMD-kit image from `mlmd`:

    python native/tools/make_interchange_fixture.py native/fixtures

Builds a very small untrained energy model of two types in the PyTorch backend,
a hybrid of an se_e2_a descriptor with a net per pair of types and timesteps,
an se_e2_a descriptor with a net per neighbor type (`type_one_side`) and
another activation, an se_e2_r and an se_e3 descriptor, each with radii, slots,
widths and statistics of its own. Freezes it, reads it back and writes
`deepmd-3.1.3-interchange.yaml` with DeePMD-kit's own functions.
`test_export_deepmd.py` converts that file to a native model and back.
"""
import os
import sys
import tempfile
from pathlib import Path

os.environ.setdefault('CUDA_VISIBLE_DEVICES', '-1')
import numpy as np  # noqa: E402
import torch  # noqa: E402
from deepmd.dpmodel.utils.serialization import save_dp_model  # noqa: E402
from deepmd.pt.model.model import get_model  # noqa: E402
from deepmd.pt.utils.serialization import serialize_from_file  # noqa: E402

SEED = 20261221
PARTS = [
    dict(type='se_e2_a', rcut=4.0, rcut_smth=0.5, sel=[2, 1], neuron=[2, 4], axis_neuron=2,
         type_one_side=False, resnet_dt=True, activation_function='tanh'),
    dict(type='se_e2_a', rcut=3.5, rcut_smth=1.0, sel=[1, 2], neuron=[3, 3], axis_neuron=1,
         type_one_side=True, resnet_dt=False, activation_function='softplus'),
    dict(type='se_e2_r', rcut=4.0, rcut_smth=0.8, sel=[2, 1], neuron=[2, 4], resnet_dt=False,
         activation_function='tanh'),
    dict(type='se_e3', rcut=3.0, rcut_smth=0.6, sel=[1, 1], neuron=[2, 4], resnet_dt=True,
         activation_function='tanh'),
]


def main():
    out = Path(sys.argv[1])
    rng = np.random.default_rng(SEED)
    model = get_model({
        'type_map': ['O', 'H'],
        'descriptor': {'type': 'hybrid', 'list': [dict(part, precision='float64', seed=SEED + i)
                                                  for i, part in enumerate(PARTS)]},
        'fitting_net': {'neuron': [3, 3], 'resnet_dt': True, 'activation_function': 'tanh',
                        'precision': 'float64', 'seed': SEED + len(PARTS)}})
    tensor = lambda values: torch.tensor(values, dtype=torch.float64)
    for part in model.atomic_model.descriptor.descrpt_list:
        core = getattr(part, 'sea', None) or getattr(part, 'seat', None) or part
        mean, std = np.zeros(core['davg'].shape), np.ones(core['dstd'].shape)
        # Per center type, the same for every slot: the radial entry, then the three directions.
        for center in range(len(mean)):
            mean[center, :, 0], std[center, :, 0] = rng.uniform(0.05, 0.2), rng.uniform(0.2, 0.5)
            std[center, :, 1:] = rng.uniform(0.1, 0.3)
        core['davg'], core['dstd'] = tensor(mean), tensor(std)
    model.atomic_model.out_bias[:] = tensor(rng.uniform(-4, -1, (1, 2, 1)))
    model.min_nbor_dist = tensor(0.9)
    with tempfile.TemporaryDirectory() as tmp:
        frozen = str(Path(tmp) / 'model.pth')
        torch.jit.save(torch.jit.script(model), frozen)
        save_dp_model(str(out / 'deepmd-3.1.3-interchange.yaml'), serialize_from_file(frozen))


if __name__ == '__main__':
    main()
