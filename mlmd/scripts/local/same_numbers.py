"""same_numbers.py OLD NEW [--runs 3] [--cases DIR] [--work DIR] [--only CASE,...] [--out FILE]

Whether two builds of omnimd-native-gpu-eval give the same numbers. Each build runs RUNS times on every case. Energy,
virial and forces are judged each on its own, over all frames and models of the case. Energy and virial must be
identical to the bit across all runs of both builds, wherever OLD repeats its own; where it does not (virials are summed
with atomics from a few hundred atoms on), and for the forces (always), the largest absolute difference between the
builds may be twice the largest between OLD's own runs.

The cases are the benchmark's (DIR, default mlmd/bench/cases or OMNIMD_BENCH_CASES): water frames of 192 to 12,288 atoms
and hydroxyapatite ones of 88 to 704, float64 and float32, the exact networks and tables stored or looked up, a
committee of four, se_e2_r, se_e3, two hybrids, and three frames in a batch. The files are not in the repository. The
water ones are generated, see mlmd/bench/README.md. The hydroxyapatite ones need data that is not public:
hap/SYSTEM.frame.jsonl is the first frame of SYSTEM in the frames.jsonl of mlmd/bench/hap_prepare.py, and
hap-iter0-pre/ens4-f32-{0..3} are four se_e2_a models trained by omnimd-native-gpu-train, which nothing here makes again.
Without them, name the other cases with --only.

Prints what it was run with (provenance.py: sha256 of both builds and of every input) and a line per case, also into
FILE, which must not exist. Exits 1 when a case fails.
"""
import argparse
import itertools
import json
import os
import pathlib
import subprocess
import sys

import provenance

HERE = pathlib.Path(__file__).resolve().parent
F32_TABLES = ['--precision', 'float32', '--compress', '0.5']
F64_TABLES = ['--precision', 'float64', '--compress', '0.5']
F64 = ['--precision', 'float64']


def replicated(source, target, n):
    """The frame of `source`, n times along each cell vector."""
    frame = json.loads(source.read_text(encoding='utf-8').splitlines()[0])
    cell = frame['cell']
    positions, species = [], []
    for shift in itertools.product(range(n), repeat=3):
        for position, name in zip(frame['positions'], frame['species']):
            positions.append([position[k] + sum(shift[a] * cell[a][k] for a in range(3)) for k in range(3)])
            species.append(name)
    frame.update(positions=positions, species=species, cell=[[v * n for v in row] for row in cell])
    target.write_text(json.dumps(frame) + '\n', encoding='utf-8')


def repeated(source, target, n):
    """The frame of `source`, n times one after the other."""
    frame = source.read_text(encoding='utf-8').splitlines()[0]
    target.write_text(n * f'{frame}\n', encoding='utf-8')


def table(cases, work):
    """Case names, each with its frames, its models (the first, then further members) and options; and for the frames
    that are made here, below `work`, what makes them."""
    water = cases / 'water-se_e2_a-float64.native.json'
    members = [cases / f'hap-iter0-pre/ens4-f32-{k}.native.json' for k in range(4)]
    hap88 = cases / 'hap/hap_bulk__H4Ca20O52P12.frame.jsonl'
    hap169 = cases / 'hap/hap001_water_co2__C2H54Ca20O81P12.frame.jsonl'
    hap704 = work / 'hap-704.jsonl'
    batch = work / 'water-192x3.jsonl'
    made = {hap704: lambda: replicated(hap88, hap704, 2),
            batch: lambda: repeated(cases / 'water-192.jsonl', batch, 3)}

    def of(directory, descriptor):
        return [cases / directory / f'water-{descriptor}-float64.native.json']

    return {
        'w12288-f64': (cases / 'water-12288.jsonl', [water], F64),
        'w192-f64': (cases / 'water-192.jsonl', [water], F64),
        'w1536-f32t': (cases / 'water-1536.jsonl', [water], F32_TABLES),
        'w192-f32t': (cases / 'water-192.jsonl', [water], F32_TABLES),
        'hap88-ens4-f32t': (hap88, members, F32_TABLES),
        'hap704-ens4-f32t': (hap704, members, F32_TABLES),
        'hap704-ens4-f64t-stored': (hap704, members, [*F64_TABLES, '--inline-tables', 'off']),
        'hap88-f64t-lookup': (hap88, members[:1], [*F64_TABLES, '--inline-tables', 'on']),
        'hap169-f64': (hap169, members[:1], F64),
        'hap169-f32t': (hap169, members[:1], F32_TABLES),
        'hybrid1536-f64': (cases / 'hybrid/water-1536.jsonl', of('hybrid', 'hybrid'), F64),
        'ser1536-f64': (cases / 'se-r/water-1536.jsonl', of('se-r', 'se_e2_r'), F64),
        'ser192-f32t': (cases / 'se-r/water-192.jsonl', of('se-r', 'se_e2_r'), F32_TABLES),
        'see3-1536-f64': (cases / 'se-e3/water-1536.jsonl', of('se-e3', 'se_e3'), F64),
        'see3-192-f32t': (cases / 'se-e3/water-192.jsonl', of('se-e3', 'se_e3'), F32_TABLES),
        'see3-1536-f64t': (cases / 'se-e3/water-1536.jsonl', of('se-e3', 'se_e3'), F64_TABLES),
        'hye3-1536-f64': (cases / 'hybrid_e3/water-1536.jsonl', of('hybrid_e3', 'hybrid_e3'), F64),
        'hye3-192-f32t': (cases / 'hybrid_e3/water-192.jsonl', of('hybrid_e3', 'hybrid_e3'), F32_TABLES),
        'w192-f64-batch3': (batch, [water], [*F64, '--batch', '3']),
    }, made


def records(exe, frames, models, options):
    command = [exe, models[0], *itertools.chain.from_iterable(('--member', m) for m in models[1:]), *options]
    with open(frames, 'rb') as file:
        run = subprocess.run([str(part) for part in command], stdin=file, capture_output=True)
    if run.returncode != 0:
        sys.exit(f'{exe} fails: {run.stderr.decode("utf-8", "replace")[-600:]}')
    return [json.loads(line) for line in run.stdout.decode('utf-8').splitlines() if line.strip()]


def split(record):
    """The energies, the virials and the forces, each as (path, numbers) pairs. Anything else goes with the energies."""
    energies, virials, forces = [], [], []

    def walk(value, path):
        items = value.items() if isinstance(value, dict) else ((str(n), item) for n, item in enumerate(value))
        for key, item in sorted(items):
            if key == 'units':
                continue
            if 'force' in key:
                forces.append((path + key, item))
            elif isinstance(item, dict) or isinstance(item, list) and any(isinstance(x, dict) for x in item):
                walk(item, f'{path}{key}.')
            else:
                (virials if 'virial' in key else energies).append((path + key, item))

    walk(record, '')
    return energies, virials, forces


def numbers(value):
    if isinstance(value, list):
        for item in value:
            yield from numbers(item)
    elif isinstance(value, (int, float)):
        yield float(value)


def difference(a, b):
    a, b = (list(numbers([value for _, value in side])) for side in (a, b))
    if len(a) != len(b):
        sys.exit('the builds give different numbers of values')
    return max((abs(x - y) for x, y in zip(a, b)), default=0.0)


def main():
    parser = argparse.ArgumentParser(description=__doc__.split('\n\n')[1])
    parser.add_argument('old', type=pathlib.Path)
    parser.add_argument('new', type=pathlib.Path)
    parser.add_argument('--runs', type=int, default=3)
    parser.add_argument('--cases', type=pathlib.Path,
                        default=os.environ.get('OMNIMD_BENCH_CASES') or HERE.parents[1] / 'bench' / 'cases')
    parser.add_argument('--work', type=pathlib.Path, default=pathlib.Path('same-numbers-work'),
                        help='where the generated frames go')
    parser.add_argument('--only', help='case names, separated by commas')
    parser.add_argument('--out', type=pathlib.Path)
    args = parser.parse_args()
    if args.runs < 2:
        parser.error('--runs must be at least 2: OLD is compared with itself')
    old, new = args.old.resolve(), args.new.resolve()
    args.work.mkdir(parents=True, exist_ok=True)
    cases, made = table(args.cases, args.work)
    if args.only:
        unknown = set(args.only.split(',')) - set(cases)
        if unknown:
            parser.error(f'no case {", ".join(sorted(unknown))}; there are {", ".join(cases)}')
        cases = {name: cases[name] for name in args.only.split(',')}
    inputs = sorted({path for frames, models, _ in cases.values() for path in (frames, *models)})
    for path in inputs:
        if path in made:
            made[path]()
    out = open(args.out, 'x', encoding='utf-8') if args.out else None

    def say(line):
        print(line, flush=True)
        if out:
            print(line, file=out, flush=True)

    record = provenance.describe(HERE.parents[2], os.environ.get('OMNIMD_TOOLCHAIN_ROOT'), {'old': old, 'new': new})
    # By their path below DIR (work/... for those made here): several directories have files of the same name.
    record['inputs'] = {f'work/{path.name}' if path in made else path.relative_to(args.cases).as_posix():
                        provenance.sha256(path) for path in inputs}
    say(json.dumps(record, indent=1))
    say(f'{args.runs} runs of each build; E: energy, V: virial, F: forces (eV, eV/A). same: to the bit, in the runs of '
        'OLD (oo) and in all; o-o, o-n: the largest difference between runs of OLD, and between OLD and NEW')
    titles = ['E oo same', 'E same', 'E o-o', 'E o-n', 'V oo same', 'V same', 'V o-o', 'V o-n', 'F o-o', 'F o-n']
    say(f'{"case":<24}' + ''.join(f' {title:>9}' for title in titles) + '  verdict')
    bad = 0
    for name, (frames, models, options) in cases.items():
        ours = [split(records(old, frames, models, options)) for _ in range(args.runs)]
        theirs = [split(records(new, frames, models, options)) for _ in range(args.runs)]
        good, columns = True, []
        for part, quantity in enumerate(('energy', 'virial', 'forces')):
            old_repeats = all(run[part] == ours[0][part] for run in ours)
            all_same = all(run[part] == ours[0][part] for run in ours + theirs)
            spread = max(difference(a[part], b[part]) for a, b in itertools.combinations(ours, 2))
            change = max(difference(a[part], b[part]) for a in ours for b in theirs)
            if quantity == 'forces':
                good &= change <= 2 * spread
            else:
                good &= all_same if old_repeats else change <= 2 * spread
                columns += [str(old_repeats), str(all_same)]
            columns += [f'{spread:.2e}', f'{change:.2e}']
        bad += not good
        say(f'{name:<24}' + ''.join(f' {column:>9}' for column in columns) + f'  {"ok" if good else "FAIL"}')
    say(f'{len(cases)} cases, {bad} failing')
    sys.exit(1 if bad else 0)


if __name__ == '__main__':
    main()
