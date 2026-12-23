"""Tests of deepmd_replay.py without a trainer or a device (needs numpy).

    python -m unittest discover -s mlmd/bench -p "test_*.py"

A stand-in takes the place of `omnimd-native-gpu-train`: it reads the requests
and datasets the script writes, visits the frames as the trainer does and
trains three numbers whose end depends on every frame, on the order of the
steps and on the learning rate. The same three numbers trained straight from
DeePMD-kit's record are the run that is replayed. So a replay arrives at them
only if every step had the right frames, and a wrong order must be seen.
"""
import contextlib
import io
import json
import math
import sys
import tempfile
import unittest
import unittest.mock
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import deepmd_replay as replay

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
    return {'descriptor': {'kind': 'se_e2_a', 'embedding': [theta[0]]}, 'fitting': [theta[1], theta[2]]}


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
        theta = np.array(started['descriptor']['embedding'] + started['fitting'])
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
            curve.append(f'{k} {error:.6e} {2 * error:.6e} 0 0')
            if 'save_freq' in training and (k + 1) % training['save_freq'] == 0 and k + 1 < total:
                snapshot = f"{request['output']}.step-{k + 1}"
                Path(snapshot).write_text(json.dumps(model(theta.tolist())), encoding='utf-8')
                Path(snapshot + '.adam').write_text(str(k + 1))
        Path(training['disp_file']).write_text('\n'.join(curve) + '\n', encoding='utf-8')
        Path(request['output']).write_text(json.dumps(model(theta.tolist())), encoding='utf-8')

    def wait(self):
        return 0

    def poll(self):
        return 0

    def kill(self):
        pass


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
        self.place = tempfile.TemporaryDirectory()
        self.addCleanup(self.place.cleanup)
        self.work = Path(self.place.name)

    def run_directory(self, record, batch):
        """What a DeePMD-kit run with this record leaves, the data set and the initial model."""
        run, names = self.work / 'run', list(SYSTEMS)
        run.mkdir()
        theta, log = START, []
        for n, (k, rows) in enumerate(record):
            theta, error = step(theta, [features(f'{names[k]}/{row}') for row in rows], rate(RATE, len(record), n))
            if n == 0 or (n + 1) % 10 == 0:
                log.append(f'Batch {n + 1:7}: trn: rmse = 1.0, rmse_e = {error:.2e}, rmse_f = {2 * error:.2e}, lr = 1')
        config = {'training': {'numb_steps': len(record), 'training_data': {
            'systems': [f'/w/{name}' for name in names], 'batch_size': batch}}, 'learning_rate': RATE, 'loss': {'type': 'ener'}}
        (run / 'input.json').write_text(json.dumps(config))
        (run / 'train.log').write_text('\n'.join(log))
        (run / 'model.native.json').write_text(json.dumps(model(theta.tolist())))
        write_record(run / 'Sample_rank_0.txt', record)
        (self.work / 'initial.json').write_text(json.dumps(model(START.tolist())))
        with (self.work / 'data.jsonl').open('w') as handle:
            handle.write(json.dumps({'kind': 'header', 'header': {}}) + '\n')
            for name in (f'{system}/{row}' for system in names for row in range(SYSTEMS[system])):
                handle.write(json.dumps({'kind': 'frame', 'data': {
                    'index': 0, 'id': name, 'frame': {'x': features(name).tolist()}, 'labels': {}}}) + '\n')
        (self.work / 'omnimd-native-gpu-train').write_text('')
        return run

    def other(self, run, record, **changed):
        """A record outside the run, beside the input of a run like it but for what is `changed`."""
        write_record(self.work / 'other/record.txt', record)
        config = json.loads((run / 'input.json').read_text())
        config['training'].update(changed)
        (self.work / 'other/input.json').write_text(json.dumps(config))
        return self.work / 'other/record.txt'

    def replay(self, run, *more):
        """The largest distance of a trained number from the run's, over how far the run moved it."""
        out = self.work / f'out-{len(list(self.work.glob("out-*")))}'
        command = ['deepmd_replay.py', run, self.work / 'data.jsonl', self.work / 'initial.json', self.work, out, '--share-card', *more]
        with unittest.mock.patch.object(replay.subprocess, 'Popen', Trainer), unittest.mock.patch.object(sys, 'argv', [str(c) for c in command]), \
                contextlib.redirect_stdout(io.StringIO()):
            replay.main()
        parts = json.loads((out / 'replay.json').read_text(encoding='utf-8'))['parameters'].values()
        return max(p['largest_difference'] / p['mean_change_by_deepmd'] for p in parts)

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

    def test_the_schedule_is_the_trainers(self):
        """Values of the trainer's own unit test."""
        for lr, steps, expected in (({'start_lr': 2e-4, 'stop_lr': 1e-8, 'decay_steps': 700}, 300000,
                                     {699: 2e-4, 700: 0.00019543136212907288, 299999: 1.0132922164651701e-08}),
                                    ({'start_lr': 1e-3, 'stop_lr': 1e-6, 'decay_steps': 5000}, 2000,
                                     {0: 1e-3, 699: 0.00012589254117941674, 1999: 1.4125375446227544e-06})):
            values, _ = replay.schedule(lr, steps)
            for k, value in expected.items():
                self.assertAlmostEqual(values[k] / value, 1.0, delta=1e-12)


if __name__ == '__main__':
    unittest.main()
