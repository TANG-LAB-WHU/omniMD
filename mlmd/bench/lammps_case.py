"""LAMMPS input of one case for `timings_in_turn.py`, and what the log of the run says.

One start of LAMMPS runs one frame with one model: untimed steps first, then the
timed ones, each a `run` of its own, so that the log has a loop time for each.
"""

MASS = {'Ca': 40.078, 'P': 30.9738, 'O': 15.999, 'H': 1.008, 'C': 12.011}
HEAD = """units metal
boundary p p p
atom_style atomic
read_data {data}
{masses}
pair_style deepmd {model}
pair_coeff * * {types}
"""
# The atoms held: a time step of 1e-6 fs, so that every step evaluates the frame of the case, as `bench_deepmd.py --held`
HELD = """velocity all create 300.0 12345 mom yes rot yes
timestep 1.0e-9
fix 1 all nve
thermo 100
run {untimed}
run {timed}
"""
# The protocol and the threads of the HAP runs, as in hap_lammps.py; with a skin of 0 also their neighbor settings
HAP_THREADS = ['OMP_NUM_THREADS=2', 'DP_INTRA_OP_PARALLELISM_THREADS=2', 'DP_INTER_OP_PARALLELISM_THREADS=1']
DYNAMICS = """neighbor {skin} bin
neigh_modify every 1 delay 0 check yes
velocity all create 300.0 20261329 mom yes rot yes dist gaussian
fix 1 all nvt temp 300.0 300.0 0.05
timestep 0.0005
thermo 50
run {untimed}
run {timed}
"""


def data_file(frame, type_map):
    """The frame as a LAMMPS data file with every digit. LAMMPS takes a cell only with a along x and b in the xy plane;
    what is left there of an old rotation (6e-16 A in the frame of 88 atoms) is dropped, anything larger refused."""
    (ax, ay, az), (bx, by, bz), (cx, cy, cz) = frame['cell']
    if max(abs(ay), abs(az), abs(bz)) > 1e-12 or min(ax, by, cz) <= 0:
        raise ValueError('the cell is not one LAMMPS takes as it is')
    lines = ['frame of timings_in_turn.py', '', f'{len(frame["species"])} atoms', f'{len(type_map)} atom types', '',
             f'0.0 {ax!r} xlo xhi', f'0.0 {by!r} ylo yhi', f'0.0 {cz!r} zlo zhi']
    if bx or cx or cy:
        lines.append(f'{bx!r} {cx!r} {cy!r} xy xz yz')
    lines += ['', 'Atoms # atomic', '']
    lines += [f'{i} {type_map.index(species) + 1} {x!r} {y!r} {z!r}'
              for i, (species, (x, y, z)) in enumerate(zip(frame['species'], frame['positions']), 1)]
    return '\n'.join(lines) + '\n'


def input_file(data, model, type_map, untimed, timed, skin=None):
    """The input; `data` and `model` are paths as LAMMPS in its container sees them. With a neighbor `skin` in angstrom
    the atoms move, without one they are held."""
    masses = '\n'.join(f'mass {i} {MASS[species]}' for i, species in enumerate(type_map, 1))
    return (HEAD + (HELD if skin is None else DYNAMICS)).format(
        data=data, model=model, masses=masses, types=' '.join(type_map), untimed=untimed, timed=timed, skin=skin)


def read_log(text):
    """The finished `run`s of a log: loop_s, steps, builds (of the neighbor list), and the thermo rows, each a dictionary
    from the column's name to the text printed."""
    runs, columns, rows = [], None, []
    for line in text.splitlines():
        words = line.split()
        if words[:2] == ['Step', 'Temp']:
            columns, rows = words, []
        elif line.startswith('Loop time of') and columns:
            runs.append({'loop_s': float(words[3]), 'steps': int(words[8]), 'builds': None, 'rows': rows})
            columns = None
        elif line.startswith('Neighbor list builds =') and runs:
            runs[-1]['builds'] = int(words[-1])
        elif columns and len(words) == len(columns) and words[0].isdigit():
            rows.append(dict(zip(columns, words)))
    return runs
