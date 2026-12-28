"""Tests of neighbor_ties.py on frames whose distances are known (needs numpy).

    python -m unittest discover -s mlmd/bench -p "test_*.py"
"""
import contextlib
import io
import itertools
import json
import math
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import neighbor_ties

# From atom 0: 1, 2, 2; from 1: 1 and twice the root of 5; from 2 and 3: 2, the roots of 5 and 8.
CLUSTER = [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 2.0, 0.0], [0.0, 0.0, 2.0]]


def tied(positions, cell, rcut, sel, within=1e-9):
    return neighbor_ties.ties(neighbor_ties.neighbor_distances(positions, cell, rcut), rcut, sel, within)[1].tolist()


class Ties(unittest.TestCase):
    def test_a_cluster(self):
        for sel, atoms in ((1, []), (2, [0, 1]), (3, []), (9, [])):
            self.assertEqual(tied(CLUSTER, None, 10.0, sel), atoms, sel)

    def test_what_is_beyond_the_cutoff_does_not_count(self):
        self.assertEqual(tied(CLUSTER, None, 2.1, 2), [0])
        self.assertEqual(tied(CLUSTER, None, 1.9, 2), [])

    def test_how_near_a_tie_is(self):
        for apart, atoms in ((5e-10, [0, 1]), (3e-9, [])):
            self.assertEqual(tied(CLUSTER[:3] + [[0.0, 0.0, 2.0 + apart]], None, 10.0, 2), atoms, apart)
        self.assertEqual(tied(CLUSTER[:3] + [[0.0, 0.0, 2.0 + 3e-9]], None, 10.0, 2, within=1e-8), [0, 1])

    def test_the_images_of_one_atom(self):
        """Simple cubic: 6 neighbors at 3 A and 12 at 4.24. Hexagonal: 6 at 3 A in the plane, the next ones 5 A off."""
        cubic = [[3.0, 0.0, 0.0], [0.0, 3.0, 0.0], [0.0, 0.0, 3.0]]
        hexagonal = [[3.0, 0.0, 0.0], [-1.5, 1.5 * math.sqrt(3.0), 0.0], [0.0, 0.0, 5.0]]
        for cell in (cubic, hexagonal):
            for sel in range(1, 8):
                self.assertEqual(tied([[0.7, 0.1, -9.0]], cell, 5.1, sel), [] if sel == 6 else [0], (cell, sel))
        self.assertEqual(tied([[0.7, 0.1, -9.0]], cubic, 2.9, 1), [])

    def test_an_atom_half_a_cell_away_is_seen_twice(self):
        cell = [[6.0, 0.0, 0.0], [0.0, 20.0, 0.0], [0.0, 0.0, 20.0]]
        self.assertEqual(tied([[0.0, 0.0, 0.0], [3.0, 0.0, 0.0]], cell, 4.0, 1), [0, 1])
        self.assertEqual(tied([[0.0, 0.0, 0.0], [3.0 + 1e-6, 0.0, 0.0]], cell, 4.0, 1), [])

    def test_all_distances_in_an_oblique_cell(self):
        """Against every image within 10 cells, more than reach 5 A from anywhere here. The atoms are not all in one cell."""
        cell = np.array([[4.0, 0.0, 0.0], [3.5, 3.0, 0.0], [-3.0, 2.5, 3.5]])
        positions = np.random.default_rng(1).uniform(-3.0, 3.0, (4, 3))
        shifts = np.array(list(itertools.product(range(-10, 11), repeat=3))) @ cell
        found = neighbor_ties.neighbor_distances(positions, cell, 5.0)
        self.assertGreater((found <= 5.0).sum(), 40)
        for own, row in zip(positions, found):
            images = np.linalg.norm(positions[:, None] + shifts - own, axis=2).ravel()
            expected = np.sort(images[images <= 5.0])
            self.assertEqual(expected[0], 0.0)  # the atom itself
            np.testing.assert_allclose(row[row <= 5.0], expected[1:], rtol=0.0, atol=1e-12)

    def test_a_data_set(self):
        apart = CLUSTER[:3] + [[0.0, 0.0, 2.5]]
        lines = [{'kind': 'header', 'header': {}},
                 *({'kind': 'frame', 'data': {'index': n, 'id': f'A/{n}',
                                                   'frame': {'positions': positions, 'cell': None}, 'labels': {}}}
                   for n, positions in enumerate((CLUSTER, apart))), {'kind': 'completed', 'frames': 2, 'source_sha256': {}}]
        with tempfile.TemporaryDirectory() as place:
            path = Path(place) / 'data.jsonl'
            path.write_text(''.join(json.dumps(line) + '\n' for line in lines))
            said = io.StringIO()
            with contextlib.redirect_stdout(said):
                neighbor_ties.main([str(path), '--rcut', '2.1', '--sel', '2', '--keep', str(Path(place) / 'kept.jsonl')])
            kept = [json.loads(line) for line in (Path(place) / 'kept.jsonl').read_text().splitlines()]
        self.assertEqual(kept, [lines[0], {**lines[2], 'data': {**lines[2]['data'], 'index': 0}}, {**lines[3], 'frames': 1}])
        report = json.loads(said.getvalue())
        self.assertEqual((report['frames'], report['atoms_beyond_sel'], report['frames_with_ties']), (2, 1, ['A/0']))
        self.assertEqual(report['ties'], [{'frame': 'A/0', 'atom': 0, 'distances': [2.0, 2.0]}])


if __name__ == '__main__':
    unittest.main()
