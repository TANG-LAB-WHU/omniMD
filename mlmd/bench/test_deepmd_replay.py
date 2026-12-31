"""Tests of deepmd_replay.py without a trainer or a device (needs numpy).

    python -m unittest discover -s mlmd/bench -p "test_*.py"

A stand-in takes the place of `omnimd-native-gpu-train`: it reads the requests
and datasets the script writes, visits the frames as the trainer does and
trains three numbers whose end depends on every frame, on the order of the
steps and on the learning rate. The same three numbers trained straight from
DeePMD-kit's record are the run that is replayed. So a replay arrives at them
only if every step had the right frames, and a wrong order must be seen.
`deepmd_train.py` is tested up to the input script it writes.
"""
import contextlib
import copy
import io
import json
import math
import sys
import tempfile
import types
import unittest
import unittest.mock
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import deepmd_replay as replay
import deepmd_train as train

FIXTURES = Path(__file__).resolve().parent.parent / 'native' / 'fixtures'
MASK = (1 << 64) - 1
SYSTEMS = {'A': 9, 'B': 5, 'C': 4}  # frames; in batches of 4 the last one of A and of B has one frame
RATE = {'type': 'exp', 'start_lr': 1e-1, 'stop_lr': 1e-3, 'decay_steps': 7}
START = np.array([0.3, -0.2, 0.1])


def features(name):
    """Three numbers of a frame, by its id."""
    system, row = name.split('/')
    return np.array([ord(system) - 64.0, int(row) + 0.5, 1.0]) / 5.0


def step(theta, seen, lr):
    """One step on the mean over the batch; also the 'errors' it displays."""
    x = np.array(seen)
    miss = x @ theta - np.sin(3.0 * x[:, 1])
    return theta - lr * (miss[:, None] * x).mean(axis=0), math.sqrt((miss ** 2).mean())


def rate(lr, steps, k):
    """The trainer's `Schedule`, written again."""
    decay = lr['decay_steps']
    if decay >= steps:
        decay = 100 if steps // 10 > 100 else steps // 100 + 1
    return lr['start_lr'] * (lr['stop_lr'] / lr['start_lr']) ** ((k // decay) * decay / steps)


class SplitMix:
    """The trainer's `Rng`, written again."""

    def __init__(self, seed):
        self.state = seed & MASK

    def shuffle(self, order):
        for i in range(len(order) - 1, 0, -1):
            self.state = (self.state + 0x9e3779b97f4a7c15) & MASK
            z = self.state
            z = ((z ^ (z >> 30)) * 0xbf58476d1ce4e5b9) & MASK
            z = ((z ^ (z >> 27)) * 0x94d049bb133111eb) & MASK
            j = (z ^ (z >> 31)) % (i + 1)
            order[i], order[j] = order[j], order[i]


def model(theta):
    return {'type_map': ['H'], 'descriptor': {'kind': 'se_e2_a', 'embedding': [theta[0]]}, 'fitting': [theta[1], theta[2]]}


def dpa1(theta, tebd_bias=True):
    """A dpa1 model with the keys of its file: one of the three numbers in each of its three nets."""
    def net(weight, bias=0.5):
        return {'layers': [{'weights': [[weight]], 'bias': [bias], 'activation': 'linear', 'residual': 'none', 'timestep': None}]}
    return {'format': 'omnimd-native-dpa1', 'version': 1, 'precision': 'float64', 'units': 'EvAngstrom', 'type_map': ['H'],
            'descriptor': {'kind': 'dpa1', 'attn_layer': 0, 'tebd_input_mode': 'concat', 'rcut': 4.0, 'rcut_smth': 0.5,
                           'sel': [27], 'axis_neuron': 1, 'normalization': [{'mean': [0.0] * 4, 'std': [0.3, 0.2, 0.2, 0.2]}],
                           'type_one_side': True, 'concat_output_tebd': False, 'use_tebd_bias': tebd_bias,
                           'type_embedding': net(theta[0], 0.5 if tebd_bias else 0.0), 'embedding': net(theta[1])},
            'fitting': net(theta[2]), 'atom_energy_bias': [-1.0]}


def theta_of(read):
    """The three numbers of a model of either kind."""
    descriptor = read['descriptor']
    if descriptor['kind'] != 'dpa1':
        return np.array(descriptor['embedding'] + read['fitting'])
    return np.array([net['layers'][0]['weights'][0][0]
                     for net in (descriptor['type_embedding'], descriptor['embedding'], read['fitting'])])


def like(read, theta):
    """The model `read` with other three numbers."""
    descriptor = read['descriptor']
    return dpa1(theta, descriptor['use_tebd_bias']) if descriptor['kind'] == 'dpa1' else model(theta)


def tester(command, **_):
    """Stands in for `subprocess.run` of `omnimd-native-gpu-test`: errors that follow from the model. The
    dataset's name says whether its frames have a virial, and whether the test fails."""
    if 'failing' in Path(command[2]).name:
        return types.SimpleNamespace(returncode=1, stdout='', stderr='test stopped: no device\n')
    error = float(np.linalg.norm(theta_of(json.loads(Path(command[1]).read_text(encoding='utf-8')))))
    labelled = 'virial' in Path(command[2]).name
    return types.SimpleNamespace(returncode=0, stderr='', stdout=json.dumps({'all': {
        'frames': 5, 'atoms': 40, 'energy_rmse_per_atom': error, 'force_rmse': 2 * error,
        'virial_rmse_per_atom': 3 * error if labelled else None, 'virial_frames': 4 if labelled else 0}}))


class Trainer:
    """Stands in for `subprocess.Popen` of the trainer: runs the request to its end."""
    returncode = 0

    def __init__(self, command, **_):
        request = json.loads(Path(command[1]).read_text(encoding='utf-8'))
        training, lr = request['training'], request['learning_rate']
        with open(request['dataset'], encoding='utf-8') as handle:
            frames = [r['data'] for r in map(json.loads, handle) if r['kind'] == 'frame']
        assert len(frames) <= 10000 and len({f['id'] for f in frames}) == len(frames)
        started = json.loads(Path(request['model']).read_text(encoding='utf-8'))
        theta = theta_of(started)
        first = int(Path(training['optimizer_state']).read_text()) if 'optimizer_state' in training else 0
        random, order = SplitMix(training['seed'] ^ ((first * 0x9e3779b97f4a7c15) & MASK)), list(range(len(frames)))
        cursor, total, curve = len(order), training['numb_steps'], ['#']
        for k in range(first, total):
            seen = []
            for _ in range(training['batch_size']):
                if cursor == len(order):
                    random.shuffle(order)
                    cursor = 0
                seen.append(frames[order[cursor]]['frame']['x'])
                cursor += 1
            theta, error = step(theta, seen, rate(lr, total, k))
            curve.append(f'{k} {error:.6e} {2 * error:.6e} {3 * error:.6e} 0')
            if 'save_freq' in training and (k + 1) % training['save_freq'] == 0 and k + 1 < total:
                snapshot = f"{request['output']}.step-{k + 1}"
                Path(snapshot).write_text(json.dumps(like(started, theta.tolist())), encoding='utf-8')
                Path(snapshot + '.adam').write_text(str(k + 1))
        Path(training['disp_file']).write_text('\n'.join(curve) + '\n', encoding='utf-8')
        Path(request['output']).write_text(json.dumps(like(started, theta.tolist())), encoding='utf-8')

    def wait(self):
        return self.returncode

    def poll(self):
        return self.returncode

    def kill(self):
        raise AssertionError('stopped, but it had ended')


def failing(part, code=1, leaves=(), stopped=False):
    """A trainer that fails in one part with this code after it has written the files that end in `leaves`. The
    output it reserved stays, empty. With `stopped` it fails only when it is stopped: it runs until then."""
    class Failing(Trainer):
        asked = False

        def __init__(self, command, stdout, **_):
            super().__init__(command)
            if Path(command[1]).name != f'part-{part}.json':
                return
            self.returncode = None if stopped else code
            stdout.write('training stopped: CUDA_ERROR_ILLEGAL_ADDRESS\n')
            output = Path(json.loads(Path(command[1]).read_text(encoding='utf-8'))['output'])
            for file in output.parent.glob(output.name + '*'):
                if not file.name.endswith(tuple(leaves) or ('nothing',)):
                    file.unlink()
            output.write_text('')

        def poll(self):
            # It still runs when it is first asked, so it fails while its snapshot is watched.
            asked, self.asked = self.asked, True
            return self.returncode if asked else None

        def wait(self):
            assert self.returncode is not None, 'waits for one that runs on'
            return self.returncode

        def kill(self):
            assert self.returncode is None, 'stopped, but it had ended'
            self.returncode = code
    return Failing


def sampler(steps, batch, seed=3):
    """Batches of one system each, as DeePMD-kit draws them: the last batch of an epoch of a system is what is left."""
    random, left, record = np.random.default_rng(seed), {}, []
    for _ in range(steps):
        k = int(random.integers(len(SYSTEMS)))
        if not left.get(k):
            left[k] = random.permutation(list(SYSTEMS.values())[k]).tolist()
        record.append((k, left[k][:batch]))
        left[k] = left[k][batch:]
    return record


def write_record(path, record):
    path.parent.mkdir(exist_ok=True)
    path.write_text(''.join(f'Step {n}: sample system{k}  frame{rows}\n' for n, (k, rows) in enumerate(record)))


class Replay(unittest.TestCase):
    def setUp(self):
        self.trainer, self.options = Trainer, ('--share-card',)
        self.place = tempfile.TemporaryDirectory()
        self.addCleanup(self.place.cleanup)
        self.work = Path(self.place.name)

    def run_directory(self, record, batch, make=model, virial=False):
        """What a DeePMD-kit run with this record leaves, the data set and the initial model. With `virial`
        the loss has that term and every frame a label (but the log says `nan` for batch 10)."""
        run, names = self.work / 'run', list(SYSTEMS)
        run.mkdir()
        theta, log = START, []
        for n, (k, rows) in enumerate(record):
            theta, error = step(theta, [features(f'{names[k]}/{row}') for row in rows], rate(RATE, len(record), n))
            if n == 0 or (n + 1) % 10 == 0:
                stress = f', rmse_v = {math.nan if n == 9 else 3 * error:8.2e}' if virial else ''
                log.append(f'Batch {n + 1:7}: trn: rmse = 1.0, rmse_e = {error:.2e}, rmse_f = {2 * error:.2e}{stress}, lr = 1')
        loss = {'type': 'ener', **({'start_pref_v': 0.02, 'limit_pref_v': 0.02} if virial else {})}
        config = {'training': {'numb_steps': len(record), 'training_data': {
            'systems': [f'/w/{name}' for name in names], 'batch_size': batch}}, 'learning_rate': RATE, 'loss': loss}
        (run / 'input.json').write_text(json.dumps(config))
        (run / 'train.log').write_text('\n'.join(log))
        (run / 'model.native.json').write_text(json.dumps(make(theta.tolist())))
        write_record(run / 'Sample_rank_0.txt', record)
        (self.work / 'initial.json').write_text(json.dumps(make(START.tolist())))
        labels = {'virial': [[0.0] * 3] * 3} if virial else {}
        with (self.work / 'data.jsonl').open('w') as handle:
            handle.write(json.dumps({'kind': 'header', 'header': {}}) + '\n')
            for name in (f'{system}/{row}' for system in names for row in range(SYSTEMS[system])):
                handle.write(json.dumps({'kind': 'frame', 'data': {
                    'index': 0, 'id': name, 'frame': {'x': features(name).tolist()}, 'labels': labels}}) + '\n')
        (self.work / 'omnimd-native-gpu-train').write_text('')
        return run

    def other(self, run, record, **changed):
        """A record outside the run, beside the input of a run like it but for what is `changed`."""
        write_record(self.work / 'other/record.txt', record)
        config = json.loads((run / 'input.json').read_text())
        config['training'].update(changed)
        (self.work / 'other/input.json').write_text(json.dumps(config))
        return self.work / 'other/record.txt'

    def scored_file(self, name, type_map=('H',)):
        """A file for `--test`; the stand-in for the tester reads no more than its name."""
        path = self.work / name
        path.write_text(json.dumps({'kind': 'header', 'header': {'type_map': type_map}}) + '\n')
        return path

    def replay(self, run, *more):
        """The largest distance of a trained number from the run's, over how far the run moved it.
        `self.out` is the directory of the replay and `self.report` its report."""
        self.out = out = self.work / f'out-{len(list(self.work.glob("out-*")))}'
        command = ['deepmd_replay.py', run, self.work / 'data.jsonl', self.work / 'initial.json', self.work, out, *self.options, *more]
        with unittest.mock.patch.object(replay.subprocess, 'Popen', self.trainer), unittest.mock.patch.object(sys, 'argv', [str(c) for c in command]), \
                unittest.mock.patch.object(replay.time, 'sleep'), \
                unittest.mock.patch.object(replay.subprocess, 'run', tester), contextlib.redirect_stdout(io.StringIO()):
            replay.main()
        self.report = json.loads((out / 'replay.json').read_text(encoding='utf-8'))
        return max(p['largest_difference'] / p['mean_change_by_deepmd'] for p in self.report['parameters'].values())

    def refused(self, run, reason, *more):
        """The replay stops for this reason before it makes its directory, so before anything runs."""
        with self.assertRaisesRegex(SystemExit, reason):
            self.replay(run, *more)
        self.assertFalse(self.out.exists())

    def test_batches_of_several_systems_are_replayed(self):
        record = sampler(200, 4)
        self.assertGreater(sum(len(rows) == 1 for _, rows in record), 10)
        run = self.run_directory(record, 4)
        for part in ('200', '64', '30'):
            self.assertLess(self.replay(run, '--part', part), 1e-12, part)

    def test_one_frame_a_step_is_replayed(self):
        run = self.run_directory(sampler(120, 1), 1)
        self.assertLess(self.replay(run, '--part', '50'), 1e-12)

    def test_a_wrong_order_is_seen(self):
        """The control: everything as in the first test but the record."""
        record = sampler(200, 4)
        run = self.run_directory(record, 4)
        later = np.random.default_rng(1).permutation(np.arange(1, 200))
        swapped = record[:101] + [record[102], record[101]] + record[103:]
        self.assertNotEqual(record[101][0], record[102][0])  # two systems, so not the same frames twice
        # A short batch filled with other frames of its system instead of its own again.
        short = next(n for n, (_, rows) in enumerate(record) if len(rows) == 1 and n > 100)
        filled = list(record)
        filled[short] = (record[short][0], [record[short][1][0], 0, 1, 2])
        for what, wrong in (('all steps after the first', [record[0]] + [record[n] for n in later]),
                            ('two steps', swapped), ('one short batch', filled)):
            self.assertGreater(self.replay(run, '--part', '64', '--record', self.other(run, wrong)), 1e-6, what)

    def test_a_wrong_first_step_stops_the_replay(self):
        record = sampler(50, 4)
        run = self.run_directory(record, 4)
        wrong = next(b for b in record if b[0] != record[0][0])
        with self.assertRaisesRegex(SystemExit, 'the first step differs'):
            self.replay(run, '--part', '30', '--record', self.other(run, [wrong] + record[1:]))
        self.assertTrue((self.out / 'part-0.json').exists())
        self.assertFalse((self.out / 'part-1.json').exists())

    def test_a_trainer_that_fails_ends_the_replay(self):
        """Whatever it left: nothing, a snapshot that looks whole, or (the last part) only the output it reserved."""
        run = self.run_directory(sampler(90, 4), 4)
        whole = ('.step-60', '.step-60.adam')
        for options, part, leaves, code in (
                (('--share-card',), 1, (), 1), (('--share-card',), 1, whole, 1), (('--share-card',), 2, (), 3221226505),
                ((), 1, (), 1), ((), 1, whole, -9), ((), 2, (), 1)):
            with self.subTest(options=options, part=part, leaves=leaves):
                self.options, self.trainer = options, failing(part, code, leaves)
                with self.assertRaisesRegex(SystemExit, f'steps {30 * part} to {30 * part + 30} failed with code {code}: '
                                                        'training stopped: CUDA_ERROR_ILLEGAL_ADDRESS'):
                    self.replay(run, '--part', '30')
                self.assertTrue((self.out / f'part-{part}.jsonl').exists())
                self.assertFalse((self.out / f'part-{part + 1}.json').exists())
                self.assertFalse((self.out / 'replay.json').exists())

    def test_a_trainer_that_ends_without_its_snapshot_ends_the_replay(self):
        run = self.run_directory(sampler(90, 4), 4)
        for self.options in (('--share-card',), ()):
            self.trainer = failing(1, code=0)
            with self.assertRaisesRegex(SystemExit, r'steps 30 to 60 left no part-1\.native\.json\.step-60\.adam: training'):
                self.replay(run, '--part', '30')

    def test_a_trainer_stopped_by_force_has_not_failed(self):
        run = self.run_directory(sampler(90, 4), 4)
        self.options, self.trainer = (), failing(1, 1, ('.step-60', '.step-60.adam'), stopped=True)
        self.assertLess(self.replay(run, '--part', '30'), 1e-12)
        self.assertTrue(self.report['trainers_stopped_by_force'])
        self.assertEqual([file.name for file in self.out.glob('part-*.native.json')], [])

    def test_a_test_that_cannot_run_costs_no_replay(self):
        run = self.run_directory(sampler(50, 4), 4)
        self.refused(run, 'there is no file', '--test', self.work / 'missing.jsonl')
        self.refused(run, r"type map \['O', 'H'\], the model \['H'\]", '--test', self.scored_file('other.jsonl', ('O', 'H')))
        with self.assertRaisesRegex(SystemExit, 'failed with code 1 .*test stopped: no device'):
            self.replay(run, '--test', self.scored_file('failing.jsonl'))
        report = json.loads((self.out / 'replay.json').read_text(encoding='utf-8'))
        self.assertNotIn('test', report)
        self.assertEqual(len(report['displayed_steps']), 6)
        self.assertEqual(set(report['parameters']), {'embedding nets of descriptor 0 (se_e2_a)', 'fitting nets'})

    def test_the_record_of_another_run_must_have_its_order(self):
        record = sampler(200, 4)
        run = self.run_directory(record, 4)
        self.assertLess(self.replay(run, '--record', self.other(run, record)), 1e-12)
        for change in ({'seed': 8}, {'training_data': {'systems': ['/w/A'], 'batch_size': 4}},
                       {'validation_data': {'systems': ['/w/V']}, 'disp_freq': 20}):
            with self.assertRaisesRegex(SystemExit, 'another order of the frames'):
                self.replay(run, '--record', self.other(run, record, **change))
        validated = {'validation_data': {'systems': ['/w/V']}, 'disp_freq': 20}
        config = json.loads((run / 'input.json').read_text())
        config['training'].update(validated)
        (run / 'input.json').write_text(json.dumps(config))
        self.assertLess(self.replay(run, '--record', self.other(run, record)), 1e-12)
        with self.assertRaisesRegex(SystemExit, 'another order of the frames'):
            self.replay(run, '--record', self.other(run, record, disp_freq=1))
        (self.work / 'other/input.json').unlink()
        with self.assertRaisesRegex(SystemExit, 'nothing tells'):
            self.replay(run, '--record', self.work / 'other/record.txt')

    def test_what_cannot_be_replayed_is_refused(self):
        with self.assertRaisesRegex(SystemExit, 'step 1 has 3 frames'):
            replay.recorded_batches('Step 0: sample system1  frame[1, 2, 0, 3]\nStep 1: sample system0  frame[1, 2, 0]',
                                    [['a', 'b', 'c'], ['d', 'e', 'f', 'g']], 4)
        with self.assertRaisesRegex(SystemExit, 'not the record of this run'):  # a run of one frame a step
            replay.recorded_batches('Step 0: sample system0  frame[1]', [['a', 'b', 'c', 'd', 'e', 'f']], 4)
        for line in ('Step 0: sample system0  frame[2]', 'Step 0: sample system1  frame[0]'):
            with self.assertRaisesRegex(SystemExit, 'the dataset has not'):
                replay.recorded_batches(line, [['a', 'b']], 1)
        with self.assertRaisesRegex(SystemExit, 'not the line of step 1'):
            replay.recorded_batches('Step 0: sample system0  frame[1]\nStep 2: sample system0  frame[1]', [['a', 'b']], 1)
        run = self.run_directory(sampler(50, 4), 4)
        with self.assertRaisesRegex(SystemExit, 'at most 10000 frames'):
            self.replay(run, '--part', '2501')
        with self.assertRaisesRegex(SystemExit, 'cannot have the learning rate'):
            self.replay(run, '--part', '5')
        config = json.loads((run / 'input.json').read_text())
        config['training']['training_data']['systems'].reverse()
        (run / 'input.json').write_text(json.dumps(config))
        with self.assertRaisesRegex(SystemExit, 'not the same data or order'):
            self.replay(run)

    def test_every_net_of_dpa1_is_compared(self):
        run = self.run_directory(sampler(200, 4), 4, make=dpa1)
        self.assertLess(self.replay(run, '--part', '64'), 1e-12)
        names = ['type embedding', 'embedding nets of descriptor 0 (dpa1)', 'fitting nets']
        self.assertEqual(list(self.report['parameters']), names)
        trained = json.loads((run / 'model.native.json').read_text())
        for name, net in zip(names, (trained['descriptor']['type_embedding'], trained['descriptor']['embedding'], trained['fitting'])):
            for numbers in (net['layers'][0]['weights'][0], net['layers'][0]['bias']):
                numbers[0] += 0.25
                (run / 'model.native.json').write_text(json.dumps(trained))
                numbers[0] -= 0.25
                self.replay(run)
                for part, seen in self.report['parameters'].items():
                    self.assertAlmostEqual(seen['largest_difference'], 0.25 if part == name else 0.0, delta=1e-9, msg=(name, part))

    def test_an_unknown_part_is_refused(self):
        run = self.run_directory(sampler(20, 4), 4, make=dpa1)
        path = run / 'model.native.json'
        good = json.loads(path.read_text())

        def refused(reason, change):
            changed = copy.deepcopy(good)
            change(changed)
            path.write_text(json.dumps(changed))
            self.refused(run, reason)
        refused('dpa1 descriptor has numbers .*: attention$', lambda m: m['descriptor'].update(attention={'layers': [[0.5]]}))
        refused('the model has numbers .*: spin$', lambda m: m.update(spin={'virtual_scale': [0.4]}))
        refused("the kind 'dpa2'", lambda m: m['descriptor'].update(kind='dpa2'))
        refused('se_e2_a descriptor has numbers .*: type_embedding$', lambda m: m['descriptor'].update(kind='se_e2_a'))
        refused("the kind 'dpa1'", lambda m: m.update(descriptor={'kind': 'hybrid', 'list': [m['descriptor']]}))
        refused('attn_layer 2', lambda m: m['descriptor'].update(attn_layer=2))
        refused('use_tebd_bias is false', lambda m: m['descriptor'].update(use_tebd_bias=False))
        refused('no training changes', lambda m: m['descriptor']['normalization'][0].update(std=[0.3003, 0.2, 0.2, 0.2]))
        refused('no training changes', lambda m: m.update(atom_energy_bias=[-1.001]))
        # Without a trained bias the type embedding has fewer trained numbers than the initial model's.
        refused('do not have the same parts', lambda m: m.update(dpa1([0.1, 0.2, 0.3], tebd_bias=False)))
        path.write_text(json.dumps(good))
        self.assertLess(self.replay(run), 1e-12)

    def test_the_virial_is_compared(self):
        run = self.run_directory(sampler(200, 4), 4, virial=True)
        self.assertLess(self.replay(run, '--part', '64', '--test', self.scored_file('virial.jsonl')), 1e-12)
        rows = {row['step']: row for row in self.report['displayed_steps']}
        keys = {f'{program}_rmse_v_per_atom' for program in ('deepmd', 'omnimd')}
        self.assertEqual(len(rows), 21)
        for step, row in rows.items():
            self.assertEqual(keys & set(row), set() if step == 9 else keys)
            if step != 9:
                self.assertAlmostEqual(row['omnimd_rmse_v_per_atom'] / row['deepmd_rmse_v_per_atom'], 1.0, delta=6e-3)
        test = self.report['test']
        self.assertEqual((test['omnimd']['frames'], test['omnimd']['virial_frames']), (5, 4))
        self.assertEqual(set(test['omnimd_over_deepmd']), {'force_rmse', 'energy_rmse_per_atom', 'virial_rmse_per_atom'})
        for ratio in test['omnimd_over_deepmd'].values():
            self.assertAlmostEqual(ratio, 1.0, delta=1e-12)

        log = (run / 'train.log').read_text()
        first = log.splitlines()[0]
        off = first.split('rmse_v = ')[0] + 'rmse_v = 9.99e+01, lr = 1'
        (run / 'train.log').write_text(log.replace(first, off))
        with self.assertRaisesRegex(SystemExit, 'the first step differs'):
            self.replay(run)
        (run / 'train.log').write_text(log.replace(first, first.split(', rmse_v')[0]))
        self.refused(run, 'no rmse_v for batch 1$')
        (run / 'train.log').write_text(log)
        lines = (self.work / 'data.jsonl').read_text().splitlines()
        lines[1] = lines[1].replace(json.dumps([[0.0] * 3] * 3), 'null')
        (self.work / 'data.jsonl').write_text('\n'.join(lines) + '\n')
        self.refused(run, 'only some frames of A have a virial')

    def test_a_run_without_a_virial_has_none_in_its_report(self):
        run = self.run_directory(sampler(50, 4), 4)
        self.replay(run, '--test', self.scored_file('other.jsonl'))
        for row in self.report['displayed_steps']:
            self.assertEqual(set(row), {'step', 'deepmd_rmse_e_per_atom', 'deepmd_rmse_f', 'omnimd_rmse_e_per_atom', 'omnimd_rmse_f'})
        self.assertIsNone(self.report['test']['omnimd']['virial_rmse_per_atom'])
        self.assertIsNone(self.report['test']['omnimd_over_deepmd']['virial_rmse_per_atom'])
        self.assertAlmostEqual(self.report['test']['omnimd_over_deepmd']['force_rmse'], 1.0, delta=1e-12)

    def test_the_control_in_a_wrong_order(self):
        run = self.run_directory(sampler(200, 4), 4)
        self.assertLess(self.replay(run), 1e-12)
        self.assertIsNone(self.report['wrong_order_seed'])
        self.assertEqual(len(self.report['displayed_steps']), 21)
        self.assertGreater(self.replay(run, '--part', '64', '--wrong-order', '1', '--test', self.scored_file('other.jsonl')), 1e-6)
        self.assertEqual(self.report['wrong_order_seed'], 1)
        self.assertEqual([row['step'] for row in self.report['displayed_steps']], [0])  # the later ones are other frames
        self.assertNotAlmostEqual(self.report['test']['omnimd_over_deepmd']['force_rmse'], 1.0, places=9)
        steps = [[f'A/{n}'] for n in range(30)]
        wrong = replay.disordered(steps, 1)
        self.assertEqual((wrong[0], sorted(wrong)), (steps[0], sorted(steps)))
        self.assertNotEqual(wrong, steps)
        with self.assertRaisesRegex(SystemExit, 'the same in that order'):
            replay.disordered([['A/0'], ['A/1']], 1)

    def test_a_replay_from_a_changed_start(self):
        for number, make in enumerate((model, dpa1)):
            with self.subTest(make.__name__):
                self.work = Path(self.place.name) / str(number)
                self.work.mkdir()
                run = self.run_directory(sampler(200, 4), 4, make=make)
                self.assertLess(self.replay(run), 1e-12)
                moved = [p['mean_change_by_deepmd'] for p in self.report['parameters'].values()]
                self.assertIsNone(self.report['start_changed_by'])
                away = self.replay(run, '--part', '64', '--change-start', '1e-6', '--change-seed', '3')
                self.assertGreater(away, 1e-10)
                self.assertLess(away, 1e-2)
                self.assertEqual((self.report['start_changed_by'], self.report['start_change_seed']), (1e-6, 3))
                # What DeePMD-kit moved is still counted from its own initial model.
                self.assertEqual([p['mean_change_by_deepmd'] for p in self.report['parameters'].values()], moved)
                start = theta_of(json.loads((self.out / 'start.native.json').read_text(encoding='utf-8')))
                np.testing.assert_allclose(np.abs(start / START - 1.0), 1e-6, rtol=1e-6)
                self.refused(run, 'go together', '--change-start', '1e-12')
                self.refused(run, 'go together', '--change-seed', '3')
                self.refused(run, 'lost in rounding', '--change-start', '1e-17', '--change-seed', '3')

    def test_the_schedule_is_the_trainers(self):
        """Values of the trainer's own unit test."""
        for lr, steps, expected in (({'start_lr': 2e-4, 'stop_lr': 1e-8, 'decay_steps': 700}, 300000,
                                     {699: 2e-4, 700: 0.00019543136212907288, 299999: 1.0132922164651701e-08}),
                                    ({'start_lr': 1e-3, 'stop_lr': 1e-6, 'decay_steps': 5000}, 2000,
                                     {0: 1e-3, 699: 0.00012589254117941674, 1999: 1.4125375446227544e-06})):
            values, _ = replay.schedule(lr, steps)
            for k, value in expected.items():
                self.assertAlmostEqual(values[k] / value, 1.0, delta=1e-12)


def fixture(name):
    return json.loads((FIXTURES / f'{name}.native.json').read_text(encoding='utf-8'))


class Models(unittest.TestCase):
    """The parts of the repository's own native models."""

    def test_the_parts_of_dpa1_models(self):
        def count(net, bias=True):
            return sum(len(layer['weights']) * len(layer['weights'][0]) + bias * len(layer['bias'])
                       + len(layer['timestep'] or []) for layer in net['layers'])
        with_bias = set()
        for name in ('dpa1-one-side-model', 'dpa1-two-side-model', 'dpa1-tight-model', 'dpa1-doubling-model'):
            read = fixture(name)
            descriptor = read['descriptor']
            with_bias.add(descriptor['use_tebd_bias'])
            self.assertEqual({part: values.size for part, values in replay.parts(read).items()},
                             {'type embedding': count(descriptor['type_embedding'], descriptor['use_tebd_bias']),
                              'embedding nets of descriptor 0 (dpa1)': count(descriptor['embedding']),
                              'fitting nets': count(read['fitting'])}, name)
        self.assertEqual(with_bias, {True, False})

    def test_a_changed_model_is_one_the_trainer_takes(self):
        for name in ('se-r-model', 'se-e3-model', 'hybrid-model', 'dpa1-one-side-model', 'dpa1-two-side-model'):
            with self.subTest(name):
                read = fixture(name)
                new = replay.changed(read, 1e-9, 1)
                self.assertEqual(read, fixture(name))
                self.assertEqual(new, replay.changed(read, 1e-9, 1))
                self.assertNotEqual(new, replay.changed(read, 1e-9, 2))
                for old, now in zip(replay.parts(read).values(), replay.parts(new).values()):
                    some = old != 0.0
                    np.testing.assert_allclose(np.abs(now[some] / old[some] - 1.0), 1e-9, rtol=1e-5)
                    self.assertFalse(now[~some].any())
                # Everything else is as it was.
                self.assertEqual({key: value for key, value in new.items() if key not in ('descriptor', 'fitting')},
                                 {key: value for key, value in read.items() if key not in ('descriptor', 'fitting')})
                for old, now in zip(read['descriptor'].get('list') or [read['descriptor']],
                                    new['descriptor'].get('list') or [new['descriptor']]):
                    nets = ('embedding', 'type_embedding')
                    self.assertEqual({key: value for key, value in now.items() if key not in nets},
                                     {key: value for key, value in old.items() if key not in nets})
                    table = now['embedding']
                    if old['kind'] == 'se_e3':
                        self.assertTrue(all(table[i][j] == table[j][i] for i in range(len(table)) for j in range(i)))
                    elif old['kind'] != 'dpa1' and old.get('type_one_side'):
                        self.assertTrue(all(row == table[0] for row in table))


class Request(unittest.TestCase):
    """The input script `deepmd_train.py` writes; the training that follows fails here."""

    def written(self, descriptor, *more, **model_keys):
        with tempfile.TemporaryDirectory() as place:
            work = Path(place)
            for system, sets in (('A', (6, 3)), ('B', (5,))):
                for number, frames in enumerate(sets):
                    directory = work / 'systems' / system / f'set.{number:03}'
                    directory.mkdir(parents=True)
                    np.save(directory / 'coord.npy', np.zeros((frames, 6)))
                (work / 'systems' / system / 'type.raw').write_text('0\n0\n')
            request = {'model': {'type_map': ['H'], 'descriptor': descriptor, 'fitting_net': {'neuron': [4]}, **model_keys},
                       'learning_rate': {}, 'loss': {}, 'training': {'numb_steps': 1, 'batch_size': 4}}
            (work / 'request.json').write_text(json.dumps(request))
            command = ['deepmd_train.py', work / 'request.json', work / 'systems', work / 'out', *more]
            with unittest.mock.patch.object(train.subprocess, 'run', lambda *_, **__: types.SimpleNamespace(returncode=1)), \
                    unittest.mock.patch.object(sys, 'argv', [str(c) for c in command]):
                try:
                    train.main()
                except SystemExit as stop:
                    if not str(stop).startswith('dp --pt train failed'):
                        self.assertFalse((work / 'out').exists())
                        raise
            return json.loads((work / 'out' / 'input.json').read_text(encoding='utf-8'))['model']

    def test_statistics_over_all_frames(self):
        descriptor = {'type': 'se_e2_a', 'sel': [4]}
        self.assertNotIn('data_stat_nbatch', self.written(descriptor))
        self.assertEqual(self.written(descriptor, '--stat-all-frames')['data_stat_nbatch'], 9)  # both sets of A
        self.assertEqual(self.written(descriptor, data_stat_nbatch=20)['data_stat_nbatch'], 20)
        with self.assertRaisesRegex(SystemExit, 'a data_stat_nbatch of its own'):
            self.written(descriptor, '--stat-all-frames', data_stat_nbatch=20)

    def test_dpa1_needs_its_attention_layers_and_sel_written_out(self):
        for kind in ('dpa1', 'se_atten'):
            good = {'type': kind, 'attn_layer': 0, 'sel': 27}
            self.assertEqual(self.written(good)['descriptor'], {**good, 'precision': 'float64'})
            with self.assertRaisesRegex(SystemExit, "attn_layer left out.*default is 2"):
                self.written({'type': kind, 'sel': 27})
            for layers in (2, False):
                with self.assertRaisesRegex(SystemExit, f'attn_layer {layers}: '):
                    self.written({**good, 'attn_layer': layers})
            for sel in ([20, 7], [27], 'auto'):
                with self.assertRaisesRegex(SystemExit, 'must be one integer'):
                    self.written({**good, 'sel': sel})
            with self.assertRaisesRegex(SystemExit, 'sel left out'):
                self.written({'type': kind, 'attn_layer': 0})

    def test_dpa1_options_the_conversion_refuses(self):
        """Refused before the training. Left out they pass: the test above."""
        good = {'type': 'dpa1', 'attn_layer': 0, 'sel': 27, 'tebd_input_mode': 'concat', 'stripped_type_embedding': False,
                'use_econf_tebd': False, 'set_davg_zero': True, 'exclude_types': [],
                'env_protection': 0.0}
        for taken in (good, {**good, 'stripped_type_embedding': None}):
            self.assertEqual(self.written(taken)['descriptor'], {**taken, 'precision': 'float64'})
        for key, value in (('tebd_input_mode', 'strip'), ('stripped_type_embedding', True), ('use_econf_tebd', True),
                           ('set_davg_zero', False), ('exclude_types', [[0, 0]]), ('env_protection', 0.1)):
            with self.assertRaisesRegex(SystemExit, f'dpa1 with {key} '):
                self.written({**good, key: value})


if __name__ == '__main__':
    unittest.main()
