"""List the frames of a dataset in which an atom has a tie at its last neighbor slot (needs numpy).

    python bench/neighbor_ties.py DATASET.jsonl --rcut R --sel N [--within 1e-9] [--keep OTHERS.jsonl]

A `dpa1` model takes the N nearest neighbors of an atom, of whatever type. Where the
N-th and the (N+1)-th are equally far away, the order of two equal distances decides
which one is kept, and omniMD's need not be DeePMD-kit's: the two programs then compute
different descriptors of that atom. Such frames are left out of a replay for both:
`--keep` writes a dataset (a new file) of all the others, numbered anew.

Prints one JSON object. `ties` has an entry for every such atom: the frame, the number of
the atom in it (from 0), and the two distances, which differ by at most `--within` (in A).
Neighbors are counted within the cutoff only, those in other images of the cell and the
images of the atom itself among them; the cell may be triclinic, small, or absent.
`atoms_beyond_sel` counts the atoms with more than N neighbors: if it is 0, no tie was possible.
"""
import argparse
import itertools
import json
from pathlib import Path

import numpy as np


def neighbor_distances(positions, cell, rcut):
    """For every atom the distances of the others and of all images, sorted: every one within `rcut`, some beyond."""
    positions = np.array(positions, dtype=float)
    delta, shifts = positions[None] - positions[:, None], np.zeros((1, 3))
    if cell is not None:
        cell = np.array(cell, dtype=float)  # the lattice vectors are its rows
        inverse = np.linalg.inv(cell)
        # To the image within half a cell along every vector. Two faces are 1 / |column of the inverse| apart, so
        # an image k cells further along one is at least (k - 1/2) times that away.
        delta -= np.rint(delta @ inverse) @ cell
        reach = np.floor(rcut * np.linalg.norm(inverse, axis=0) + 0.5).astype(int)
        shifts = np.array(list(itertools.product(*(range(-k, k + 1) for k in reach)))) @ cell
    distances = np.linalg.norm(delta[:, :, None] + shifts, axis=3)
    atoms = np.arange(len(positions))
    distances[atoms, atoms, len(shifts) // 2] = np.inf  # the atom itself: the shift in the middle is zero
    return np.sort(distances.reshape(len(positions), -1), axis=1)


def ties(distances, rcut, sel, within):
    """The atoms with more than `sel` neighbors, and those of them with a tie at the last slot."""
    if distances.shape[1] <= sel:
        return np.array([], dtype=int), np.array([], dtype=int)
    more = np.flatnonzero(distances[:, sel] <= rcut)
    return more, more[distances[more, sel] - distances[more, sel - 1] <= within]


def main(arguments=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('dataset', type=Path)
    parser.add_argument('--rcut', type=float, required=True, help='cutoff in A')
    parser.add_argument('--sel', type=int, required=True, help='slots for neighbors of any type')
    parser.add_argument('--within', type=float, default=1e-9, help='what counts as equal, in A')
    parser.add_argument('--keep', type=Path, help='a new dataset without the frames that have a tie')
    args = parser.parse_args(arguments)
    if args.sel < 1 or not args.rcut > 0:
        raise SystemExit('--sel and --rcut must be positive')
    frames, beyond, found, kept = 0, 0, [], []
    with args.dataset.open(encoding='utf-8') as handle:
        for record in map(json.loads, handle):
            if record['kind'] != 'frame':
                if record['kind'] == 'completed':
                    record['frames'] = len(kept) - 1  # all but the header
                kept.append(record)
                continue
            frame, name = record['data']['frame'], record['data']['id']
            distances = neighbor_distances(frame['positions'], frame.get('cell'), args.rcut)
            more, tied = ties(distances, args.rcut, args.sel, args.within)
            frames, beyond = frames + 1, beyond + len(more)
            found += [{'frame': name, 'atom': int(atom), 'distances': distances[atom, args.sel - 1:args.sel + 1].tolist()}
                      for atom in tied]
            if not len(tied):
                record['data']['index'] = len(kept) - 1
                kept.append(record)
    if args.keep:
        with args.keep.open('x', encoding='utf-8', newline='\n') as handle:
            handle.writelines(json.dumps(record) + '\n' for record in kept)
    print(json.dumps({'dataset': args.dataset.as_posix(), 'rcut': args.rcut, 'sel': args.sel, 'within': args.within,
                      'frames': frames, 'kept': args.keep and args.keep.as_posix(), 'atoms_beyond_sel': beyond,
                      'frames_with_ties': list(dict.fromkeys(tie['frame'] for tie in found)), 'ties': found}, indent=1))


if __name__ == '__main__':
    main()
