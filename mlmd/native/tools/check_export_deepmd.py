"""Holds export_deepmd.py to DeepMD-kit 3.1.3 itself. Run in a DeepMD-kit image that
has the PyTorch and TensorFlow backends and LAMMPS, on the CPU unless a GPU is given.
Every command writes REPORT.json, prints it, and returns 1 if a limit is passed.

    check_export_deepmd.py repository WORK REPORT.json
        Every DeepMD model the fixture scripts of this directory build goes
        DeepMD-kit -> native -> DeepMD-kit: every parameter DeepMD-kit reads must
        be the same float64, and the frozen model must evaluate as the source does.
        The compressed model is held to the exact one, except where the embedding
        nets have timesteps, which `dp --pt compress` 3.1.3 leaves out. A dpa1 model it
        must refuse to compress; the options of the absent attention layers must change
        nothing there, and the TensorFlow model must evaluate as the PyTorch one does.
    check_export_deepmd.py model NATIVE FRAMES OMNIMD WORK REPORT.json --min-nbor-dist R
            [--deepmd GRAPH.pth GRAPH-COMPRESS.pth]
        Not for a dpa1 model, which DeepMD-kit does not compress.
        Exports a native model, makes graph.pth, graph-compress.pth and model.pb of it
        with the `dp` commands of CONVERSION.md, and compares them on FRAMES (one
        contract Frame per line) with OMNIMD, what `omnimd-native-gpu-eval NATIVE <
        FRAMES` printed. The compression error is reported and must be finite; it is
        judged only with --deepmd, a model DeepMD-kit trained and compressed, by the
        error of that one, which makes the round trip as well. It is never judged for a
        model with timesteps in the embedding nets, which the compression leaves out.
    check_export_deepmd.py errors GRAPH.pth SCORE.json REPORT.json SYSTEM...
        `dp --pt test` on DeepMD systems against what `omnimd-native-gpu-test` printed.
    check_export_deepmd.py lammps MODEL FRAMES OMNIMD INDEX WORK REPORT.json [--steps N] [--exact GRAPH.pth]
        LAMMPS with `pair_style deepmd MODEL` on one frame, a short NVT run at 300 K:
        step 0 against omniMD, every step against DeepMD-kit's Python interface.
        --exact: the uncompressed model, for a MODEL that is not equal to it (compressed,
        or a .pb with radii that float32 does not hold): what MODEL differs from it on the
        frame is allowed at step 0, and GRAPH.pth itself is held to omniMD.
"""
import argparse
from copy import deepcopy
import json
from pathlib import Path
import re
import subprocess
import sys

import numpy as np

from convert_deepmd import convert, load_data, shortest_distance
from export_deepmd import difference, export, save_data, without_tensorflow_residuals
from test_export_deepmd import bits

TOOLS = Path(__file__).resolve().parent
ROUNDING = {'energy_per_atom':1e-12, 'force':5e-12, 'virial':1e-11}  # eV/atom, eV/A, eV
COMPRESSED = 1e-6  # of the small models of `repository`, in all three units
CONVERT_TOLERANCE = {'energy_per_atom':1e-6, 'force':1e-6}
# Options of the attention layers, with values that are not the defaults: those of a dpa1 descriptor and of its part for the layers.
ATTENTION = {'attn':64, 'attn_dotr':False, 'scaling_factor':2.0, 'normalize':False, 'temperature':3.0,
             'trainable_ln':False, 'ln_eps':1e-2, 'smooth_type_embedding':False}
ATTENTION_LAYERS = {'hidden_dim':64, 'dotr':False, **{k:ATTENTION[k] for k in ('scaling_factor', 'normalize', 'temperature', 'trainable_ln', 'ln_eps')}}
LAMMPS_TOLERANCE = {'energy_per_atom':1e-10, 'force':1e-9}


class Report:
    """What was measured, with the limits it is held to."""
    def __init__(self): self.values, self.failed = {}, []

    def note(self, name, value): self.values[name] = value

    def hold(self, name, passed, value=None):
        self.values[name] = {'passed':bool(passed), **({} if value is None else {'measured':value})}
        if not passed: self.failed.append(name)

    def within(self, name, measured, limits):
        self.values[name] = {'passed':all(measured[k] <= v for k,v in limits.items()), 'measured':measured, 'limits':limits}
        if not self.values[name]['passed']: self.failed.append(name)

    def finish(self, path):
        import deepmd
        import torch
        result = {'passed':not self.failed, 'failed':self.failed, 'deepmd_version':deepmd.__version__,
                  'cuda':torch.cuda.is_available(), **self.values}
        text = json.dumps(result, indent=1) + '\n'
        Path(path).write_text(text, encoding='utf-8')
        print(text)
        return int(bool(self.failed))


def dp(*command, cwd=None):
    done = subprocess.run([str(c) for c in command], cwd=cwd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    if done.returncode: raise SystemExit(f'{" ".join(map(str, command))} failed:\n{done.stdout[-3000:]}')
    return done.stdout


def read_lines(path):
    return [json.loads(line) for line in Path(path).read_text(encoding='utf-8').splitlines() if line.strip()]


def arrays(evaluation):
    return {'energy':float(evaluation['energy']), 'forces':np.array(evaluation['forces']), 'virial':np.array(evaluation['virial'])}


def evaluate(model, frames):
    """DeepMD-kit's energy, forces and virial of contract Frames."""
    from deepmd.infer import DeepPot
    pot = DeepPot(str(model))
    types, out = pot.get_type_map(), []
    for f in frames:
        cell = None if f['cell'] is None else np.array(f['cell']).reshape(1, 9)
        energy, forces, virial = pot.eval(np.array(f['positions']).reshape(1, -1), cell, [types.index(s) for s in f['species']])
        out.append({'energy':float(energy.ravel()[0]), 'forces':forces.reshape(-1, 3), 'virial':virial.reshape(3, 3)})
    return out


def worst(one, other):
    """The largest differences between two lists of evaluations: eV/atom, eV/A, eV. A NaN counts as infinite."""
    assert len(one) == len(other)
    found = {}
    for a, b in zip(one, other):
        parts = {'energy_per_atom':abs(a['energy'] - b['energy']) / len(a['forces']), 'force':np.abs(a['forces'] - b['forces']).max()}
        if 'virial' in a and 'virial' in b: parts['virial'] = np.abs(a['virial'] - b['virial']).max()
        for key, value in parts.items(): found[key] = max(found.get(key, 0.0), float(value) if np.isfinite(value) else float('inf'))
    return found


def unread(tree):
    """Sets what DeepMD-kit never reads of a serialized model, or has written in more than
    one way, to one value, so that two trees can be compared. Says what it changed."""
    tree, notes = deepcopy(tree), set()
    model = tree['model']
    d, f = model['descriptor'], model['fitting']
    for part in d.get('list', [d]):
        nt = len(part['sel'])
        if part['type'] == 'se_e3':
            notes.add('se_e3: radial davg/dstd and the nets of (t, u) with t > u, which are not read')
            for key, value in (('davg', 0.0), ('dstd', 1.0)):
                for center in part['@variables'][key]['value']:
                    for slot in center: slot[0] = value
            nets = part['embeddings']['networks']
            for t in range(nt):
                for u in range(t): nets[t + nt*u] = None
        part['set_davg_zero'] = part['trainable'] = None
        if part['type'] == 'dpa1':
            notes.add('dpa1: the options of the attention layers, of which there are none')
            for place, options in ((part, ATTENTION), (part['attention_layers'], ATTENTION_LAYERS)):
                for key in options: place[key] = None
            part['type_embedding']['trainable'] = None
            for l in part['type_embedding']['embedding']['layers']: l['trainable'] = None
        for net in (n for n in part['embeddings']['networks'] if n):
            for l in net['layers']: l['trainable'] = None
    first, second = f['@variables']['bias_atom_e']['value'], model['@variables']['out_bias']['value'][0]
    if any(a[0] and b[0] for a, b in zip(first, second)): notes.add('two energy biases: compared as their sum')
    f['@variables']['bias_atom_e'] = model['@variables']['out_bias'] = [a[0] + b[0] for a, b in zip(first, second)]
    f['trainable'] = f['atom_ener'] = None
    for place in (f, *f['nets']['networks']): place['precision'] = 'float64' if place['precision'] == 'default' else place['precision']
    return bits(model), sorted(notes)


def count(tree):
    if isinstance(tree, dict) and tree.get('@is_variable'): return int(np.size(tree['value']))
    return sum(map(count, tree.values() if isinstance(tree, dict) else tree)) if isinstance(tree, (dict, list)) else 0


def round_trip(source, stem):
    """DeepMD-kit's file `source` through the native format to `stem`.dp and .pth, and back out
    of that frozen model by DeepMD-kit: the first difference if any, and the notes of `unread`."""
    data = load_data(source)
    save_data(export(convert(data, 'dpmodel'), shortest_distance(data)), stem.with_suffix('.dp'))
    dp('dp', 'convert-backend', stem.with_suffix('.dp'), stem.with_suffix('.pth'))
    again = stem.with_name(stem.name + '-read-by-deepmd.dp')
    dp('dp', 'convert-backend', stem.with_suffix('.pth'), again)
    (before, notes), (after, _) = unread(data), unread(load_data(again))
    return {'parameters':count(data['model']), 'first_difference':difference(before, after), 'not_compared_bit_for_bit':notes}


def compress(frozen, target, shortest):
    """`dp --pt compress` with a shortest distance given here."""
    import torch
    from deepmd.pt.model.model import get_model
    saved = torch.jit.load(str(frozen), map_location='cpu')
    model = get_model(json.loads(saved.model_def_script))
    model.load_state_dict(saved.state_dict())
    model.min_nbor_dist = torch.tensor(shortest, dtype=torch.float64)
    model.enable_compression(5, 0.01, 0.1, -1)
    torch.jit.save(torch.jit.script(model), str(target))


def embedding_timesteps(tree):
    """Whether an exported model has the timesteps that `dp --pt compress` 3.1.3 leaves out."""
    script = tree['model_def_script']['descriptor']
    return any(part['resnet_dt'] for part in script.get('list', [script]))


def check_dpa1(report, name, source, stem, frozen, on, exact):
    """What `repository` holds of dpa1 models only."""
    try: compress(frozen, stem.with_name(stem.name + '-compress.pth'), 0.8)
    except RuntimeError as error: said = str(error)
    else: said = None
    report.hold(f'{name}: DeepMD-kit refuses to compress it', said is not None and 'strip' in said, said)
    data = load_data(source)
    before, descriptor = convert(data, 'dpmodel'), data['model']['descriptor']
    descriptor.update(ATTENTION)
    descriptor['attention_layers'].update(ATTENTION_LAYERS)
    other = stem.with_name(stem.name + '-options.dp')
    save_data(data, other)
    dp('dp', 'convert-backend', other, other.with_suffix('.pth'))
    same = worst(evaluate(other.with_suffix('.pth'), on), exact)
    report.hold(f'{name}: other options of the absent attention layers',
                not any(same.values()) and difference(before, convert(data, 'dpmodel')) is None, same)
    if not descriptor['concat_output_tebd']: return  # the TensorFlow backend refuses it
    try: dp('dp', 'convert-backend', stem.with_suffix('.pth'), stem.with_suffix('.pb'))
    except SystemExit as error:  # the other models are still to be checked
        report.hold(f'{name}: TensorFlow model', False, str(error))
        return
    error = worst(evaluate(stem.with_suffix('.pb'), on), exact)
    if without_tensorflow_residuals(data['model']['fitting']) or name.endswith('tight'):
        report.note(f'{name}: TensorFlow model, which leaves out residuals or may keep other neighbors', error)
    else:
        report.within(f'{name}: TensorFlow model', error, CONVERT_TOLERANCE)


def repository(args):
    import importlib
    import deepmd.dpmodel.utils.serialization as serialization
    report, work = Report(), args.work
    sources, built = work / 'sources', work / 'fixtures'
    for folder in (work, sources, built): folder.mkdir(exist_ok=folder == work)
    write = serialization.save_dp_model

    def keep(path, data):
        """The fixture scripts write their models to temporary files: keep them."""
        if str(path).endswith('.dp'): write(str(sources / Path(path).name), deepcopy(data))
        write(path, data)
    serialization.save_dp_model = keep
    for script in ('make_deepmd_fixture', 'make_truncation_fixture', 'make_se_r_fixture', 'make_se_e3_fixture', 'make_hybrid_fixture', 'make_dpa1_fixture'):
        sys.argv = [script, str(built)]
        importlib.import_module(script).main()
    serialization.save_dp_model = write
    dp('dp', 'convert-backend', TOOLS.parent / 'fixtures' / 'deepmd-3.1.3-interchange.yaml', sources / 'interchange.dp')
    frames = {}
    for name in ('truncation', 'se-r', 'se-e3', 'hybrid', 'dpa1'):
        reference = json.loads((built / f'{name}-deepmd-reference.json').read_text())
        for case in reference.get('cases', [{**reference, 'model':'truncation-model.native.json'}]):
            frames.setdefault(case['model'].replace('-model.native.json', ''), []).append(case['frame'])
    frames['dpa1-residual'] = frames['dpa1-doubling']  # a model without a fixture, of the same four types
    two_types = json.loads((TOOLS.parent / 'fixtures' / 'frame.jsonl').read_text())
    names = sorted(p.stem for p in sources.glob('*.dp'))
    report.note('cases', names)
    for name in names:
        source, stem = sources / f'{name}.dp', work / name
        result = round_trip(source, stem)
        report.hold(f'{name}: parameters', result['first_difference'] is None, result)
        frozen = source.with_suffix('.pth')
        dp('dp', 'convert-backend', source, frozen)
        on = frames.get(name, frames['truncation'] if name == 'interchange' else [two_types, {**two_types, 'cell':None}])
        exact = evaluate(frozen, on)
        force = max(float(np.abs(e['forces']).max()) for e in exact)
        report.hold(f'{name}: the frames have forces', force > 1e-6, force)
        report.within(f'{name}: frozen model', worst(exact, evaluate(stem.with_suffix('.pth'), on)), ROUNDING)
        if load_data(source)['model']['descriptor']['type'] == 'dpa1':
            check_dpa1(report, name, source, stem, frozen, on, exact)
            continue
        errors = []
        for path in (stem.with_suffix('.pth'), frozen):
            small = path.with_name(path.stem + '-compress.pth')
            compress(path, small, 0.8)
            errors.append(worst(evaluate(small, on), exact))
        if embedding_timesteps(load_data(stem.with_suffix('.dp'))):
            report.note(f'{name}: compressed model, wrong without its timesteps', errors[0])
        else:
            report.within(f'{name}: compressed model', errors[0], dict.fromkeys(ROUNDING, COMPRESSED))
        # Infinite for an se_e3 descriptor whose radial width is above that of its directions: see export_deepmd.py.
        report.note(f"{name}: the source's own compression error", errors[1])
    return report.finish(args.report)


def model(args):
    report, work = Report(), args.work
    work.mkdir()
    frames, omnimd = read_lines(args.frames), [arrays(e) for e in read_lines(args.omnimd)]
    frozen, small, tensorflow = work / 'graph.pth', work / 'graph-compress.pth', work / 'model.pb'
    said = dp(sys.executable, TOOLS / 'export_deepmd.py', args.native, work / 'model.dp', '--min-nbor-dist', repr(args.min_nbor_dist))
    report.note('the exporter said', said.splitlines())
    dp('dp', 'convert-backend', work / 'model.dp', frozen)
    dp('dp', '--pt', 'compress', '-i', frozen, '-o', small)
    dp('dp', 'convert-backend', frozen, tensorflow)
    exact = evaluate(frozen, frames)
    report.note('frames', len(frames))
    report.within('DeepMD-kit against omniMD', worst(exact, omnimd), ROUNDING)
    compressed = evaluate(small, frames)
    error = worst(compressed, exact)
    report.hold('the compression error is finite', all(np.isfinite(v) for v in error.values()))
    report.note('compression error by frame', [worst([a], [b]) for a, b in zip(compressed, exact)])
    timesteps = embedding_timesteps(load_data(work / 'model.dp'))
    if timesteps: report.note('compressed model, wrong without its timesteps', error)
    if args.deepmd:
        graph, graph_small = args.deepmd
        theirs = evaluate(graph, frames)
        own = worst(evaluate(graph_small, frames), theirs)
        report.note("compression error of DeepMD-kit's own model", own)
        if not timesteps: report.within('compression error', error, {k:10*v for k,v in own.items()})
        dp('dp', 'convert-backend', graph, work / 'source.dp')
        result = round_trip(work / 'source.dp', work / 'round-trip')
        report.hold("round trip of DeepMD-kit's own model: parameters", result['first_difference'] is None, result)
        import torch
        one, two = (torch.jit.load(str(p), map_location='cpu').state_dict() for p in (graph, work / 'round-trip.pth'))
        differ = sorted(k for k in one.keys() | two.keys() if k not in one or k not in two or not torch.equal(one[k], two[k]))
        report.hold("round trip of DeepMD-kit's own model: state dict", not differ, {'tensors':len(one), 'different':differ[:5]})
        same = worst(evaluate(work / 'round-trip.pth', frames), theirs)
        report.hold("round trip of DeepMD-kit's own model: evaluations", not any(same.values()), same)
    elif not timesteps:
        report.note('compression error, not judged without --deepmd', error)
    report.within('TensorFlow model against the PyTorch one', worst(evaluate(tensorflow, frames), exact), CONVERT_TOLERANCE)
    return report.finish(args.report)


def errors(args):
    report, score = Report(), json.loads(args.score.read_text(encoding='utf-8'))
    # As omnimd-native-gpu-test prints it, or the first model of hap_train_score.py's file
    groups = (score if 'groups' in score else next(iter(score['models'].values())))['groups']
    for system in args.systems:
        text = dp('dp', '--pt', 'test', '-m', args.graph.resolve(), '-s', system, '-n', '1000000')
        said = {re.sub(r'\s+', ' ', name):float(value) for name, value in
                re.findall(r'(Energy RMSE/Natoms|Force\s+RMSE|Virial RMSE/Natoms)\s*:\s*([0-9.eE+-]+)', text.split('weighted average')[0])}
        group = groups[system.name]
        pairs = {name:(said.get(name), group[key]) for name, key in
                 (('Energy RMSE/Natoms', 'energy_rmse_per_atom'), ('Force RMSE', 'force_rmse'), ('Virial RMSE/Natoms', 'virial_rmse_per_atom'))}
        frames = int(re.search(r'number of test data\s*:\s*(\d+)', text).group(1))
        ok = frames == group['frames'] and all((a is None and b is None) or (a is not None and b is not None and abs(a - b) <= 1e-6*b)
                                               for a, b in pairs.values())
        report.hold(system.name, ok, {'frames':frames, **{k:list(v) for k, v in pairs.items()}})
    report.hold('every system was tested', {s.name for s in args.systems} == set(groups), len(args.systems))
    return report.finish(args.report)


INPUT = """units metal
boundary p p p
atom_style atomic
box tilt large
read_data conf.lmp
pair_style deepmd {model}
pair_coeff * *
# With a skin the forces of .pth models are wrong in 3.1.3.
neighbor 0.0 bin
neigh_modify every 1 delay 0 check yes
timestep 0.0005
thermo_style custom step temp pe
thermo_modify format float %.17g
thermo 1
dump 1 all custom 1 traj.dump id type x y z fx fy fz
dump_modify 1 sort id format float %.17g
velocity all create 300 20261221 mom yes rot yes dist gaussian
fix 1 all nvt temp 300 300 0.05
run {steps}
"""


def lammps(args):
    from ase.data import atomic_masses, atomic_numbers
    from deepmd.infer import DeepPot
    report, work = Report(), args.work
    work.mkdir()
    frame, omnimd = read_lines(args.frames)[args.index], arrays(read_lines(args.omnimd)[args.index])
    types = DeepPot(str(args.model)).get_type_map()
    # LAMMPS wants a lower triangular cell: cell = lower @ turn, and row vectors of the frame are those of LAMMPS @ turn.
    q, r = np.linalg.qr(np.array(frame['cell']).T)
    sign = np.sign(np.diag(r))
    lower, turn = (r.T * sign), (q * sign).T
    if np.linalg.det(turn) < 0: raise SystemExit('the cell of this frame is left-handed')
    positions = np.array(frame['positions']) @ turn.T
    lines = ['frame', '', f'{len(positions)} atoms', f'{len(types)} atom types', '']
    lines += [f'0 {lower[k, k]:.17g} {a}lo {a}hi' for k, a in enumerate('xyz')]
    lines += [f'{lower[1, 0]:.17g} {lower[2, 0]:.17g} {lower[2, 1]:.17g} xy xz yz', '', 'Masses', '']
    lines += [f'{i+1} {atomic_masses[atomic_numbers[t]]:.4f}' for i, t in enumerate(types)] + ['', 'Atoms', '']
    lines += [f'{i+1} {types.index(s)+1} ' + ' '.join(f'{x:.17g}' for x in p) for i, (s, p) in enumerate(zip(frame['species'], positions))]
    (work / 'conf.lmp').write_text('\n'.join(lines) + '\n')
    (work / 'in.lmp').write_text(INPUT.format(model=args.model.resolve(), steps=args.steps))
    dp('lmp', '-in', 'in.lmp', '-log', 'log.lammps', cwd=work)
    log = (work / 'log.lammps').read_text()
    thermo = [list(map(float, row.split())) for row in re.search(r'Step +Temp +PotEng *\n(.*?)\nLoop time', log, re.S).group(1).splitlines()]
    steps = [np.array([row.split() for row in block.splitlines()[1:]], dtype=float) for block in
             re.findall(r'ITEM: ATOMS[^\n]*(\n.*?)(?=ITEM: TIMESTEP|\Z)', (work / 'traj.dump').read_text(), re.S)]
    report.note('thermo (step, K, eV)', thermo[::max(1, args.steps // 4)])
    report.hold('the run', len(thermo) == len(steps) == args.steps + 1 and np.isfinite(thermo).all()
                and all(len(s) == len(positions) for s in steps), {'steps':args.steps, 'warnings':log.count('WARNING')})
    # LAMMPS gives no virial here: energy and forces are compared.
    seen = [{'energy':row[2], 'forces':s[:, 5:8]} for row, s in zip(thermo, steps)]
    python = evaluate(args.model, [{'positions':s[:, 2:5].tolist(), 'species':[types[int(t)-1] for t in s[:, 1]], 'cell':lower.tolist()} for s in steps])
    report.within('step 0 against DeepMD-kit in Python', worst(seen[:1], python[:1]), LAMMPS_TOLERANCE)
    apart = [worst([a], [b]) for a, b in zip(seen, python)]
    report.within('every step against DeepMD-kit in Python', worst(seen, python), LAMMPS_TOLERANCE)
    report.note('steps with forces off', [{'step':i, **a} for i, a in enumerate(apart) if a['force'] > LAMMPS_TOLERANCE['force']])
    here, allowed = evaluate(args.model, [frame]), dict.fromkeys(LAMMPS_TOLERANCE, 0.0)
    report.note('this model against omniMD on the frame, in Python', worst(here, [omnimd]))
    if args.exact:
        exact, name = evaluate(args.exact, [frame]), 'this model against the exact one on the frame, in Python'
        report.within('the exact model against omniMD on the frame, in Python', worst(exact, [omnimd]), ROUNDING)
        allowed = worst(here, exact)
        if args.model.suffix == '.pb': report.within(name, allowed, CONVERT_TOLERANCE)
        else: report.note(name, allowed)
    report.within('step 0 against omniMD', worst([{**seen[0], 'forces':seen[0]['forces'] @ turn}], [omnimd]),
                  {k:allowed[k] + v for k, v in LAMMPS_TOLERANCE.items()})
    return report.finish(args.report)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest='command', required=True)
    p = commands.add_parser('repository'); p.set_defaults(run=repository)
    p.add_argument('work', type=Path); p.add_argument('report', type=Path)
    p = commands.add_parser('model'); p.set_defaults(run=model)
    for name in ('native', 'frames', 'omnimd', 'work', 'report'): p.add_argument(name, type=Path)
    p.add_argument('--min-nbor-dist', type=float, required=True)
    p.add_argument('--deepmd', type=Path, nargs=2, metavar=('GRAPH', 'COMPRESSED'))
    p = commands.add_parser('errors'); p.set_defaults(run=errors)
    p.add_argument('graph', type=Path); p.add_argument('score', type=Path); p.add_argument('report', type=Path)
    p.add_argument('systems', type=Path, nargs='+')
    p = commands.add_parser('lammps'); p.set_defaults(run=lammps)
    for name in ('model', 'frames', 'omnimd'): p.add_argument(name, type=Path)
    p.add_argument('index', type=int); p.add_argument('work', type=Path); p.add_argument('report', type=Path)
    p.add_argument('--steps', type=int, default=200)
    p.add_argument('--exact', type=Path, metavar='GRAPH')
    args = parser.parse_args()
    if args.report.exists(): raise SystemExit(f'{args.report} exists already')
    return args.run(args)


if __name__ == '__main__':
    raise SystemExit(main())
