"""Fixture for `tests/stats.rs`: DeePMD-kit's input statistics for dpa1.

Run in the DeePMD-kit image from `mlmd/native`:

    python tools/make_dpa1_stats_fixture.py fixtures

Reads `stats-dataset.jsonl` (of `make_stats_fixture.py`) and writes
`dpa1-stats-deepmd-reference.json`: the widths that
`DescrptDPA1.compute_input_stats` gives per center type, with one neighbor list
for all types and `set_davg_zero`. Atoms of the dataset have up to 44 neighbors:
18 slots cut lists, 60 cut none.
"""
import json
import sys
from pathlib import Path

import numpy as np
import deepmd
from deepmd.dpmodel.descriptor.dpa1 import DescrptDPA1

RCUT, RCUT_SMTH, SEL = 4.0, 0.5, (18, 60)


def main():
    out = Path(sys.argv[1])
    records = [json.loads(line) for line in (out / 'stats-dataset.jsonl').read_text().splitlines()]
    type_map = records[0]['header']['type_map']
    # One DeePMD "system" per frame: the statistics sum over systems.
    systems = []
    for frame in (r['data']['frame'] for r in records if r['kind'] == 'frame'):
        atype = np.array([type_map.index(s) for s in frame['species']], dtype=np.int64)
        n = len(atype)
        systems.append({'coord': np.array(frame['positions']).reshape(1, n, 3), 'atype': atype.reshape(1, n),
                        'box': None if frame['cell'] is None else np.array(frame['cell']).reshape(1, 9),
                        'natoms': np.array([[n, n, *np.bincount(atype, minlength=len(type_map))]])})
    reference = {'deepmd_version': deepmd.__version__, 'rcut': RCUT, 'rcut_smth': RCUT_SMTH, 'type_map': type_map, 'cases': []}
    for sel in SEL:
        descriptor = DescrptDPA1(RCUT, RCUT_SMTH, sel, len(type_map), attn_layer=0, tebd_input_mode='concat',
                                 set_davg_zero=True, type_map=type_map, precision='float64')
        descriptor.compute_input_stats(systems)
        davg, dstd = (np.asarray(a) for a in descriptor.get_stat_mean_and_stddev())
        # DeePMD tiles the per-type values over the neighbor slots.
        assert dstd.shape == (len(type_map), sel, 4) and np.all(dstd == dstd[:, :1, :]) and np.all(davg == 0)
        reference['cases'].append({'sel': sel, 'dstd': dstd[:, 0, :].tolist()})
    (out / 'dpa1-stats-deepmd-reference.json').write_text(json.dumps(reference, indent=1) + '\n', newline='\n')


if __name__ == '__main__':
    main()
