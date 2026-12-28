"""Tests of step_one_gradient.py without DeePMD-kit, a trainer or a device (needs numpy).

    python -m unittest discover -s mlmd/bench -p "test_*.py"

The names, shapes and gradients are those PyTorch gave for the repository's small
dpa1 models (`dpa1-gradient-deepmd-reference.json`). The files of the two programs
are made up from them here; the order of omniMD's numbers is written out.
"""
import contextlib
import hashlib
import io
import json
import struct
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import step_one_gradient as gradient

FIXTURES = Path(__file__).resolve().parent.parent / 'native' / 'fixtures'
TYPES = 'atomic_model.descriptor.type_embedding.embedding.embedding_net.layers'
EMBEDDING = 'atomic_model.descriptor.se_atten.filter_layers.networks.0.layers'
FITTING = 'atomic_model.fitting_net.filter_layers.networks.0.layers'
# The parameters of the model `doubling` as omniMD's trainer has them.
ORDER = [f'{TYPES}.0.matrix',
         *(f'{EMBEDDING}.{layer}.{part}' for layer in (0, 1) for part in ('matrix', 'bias', 'idt')),
         *(f'{FITTING}.{layer}.{part}' for layer in (0, 1) for part in ('matrix', 'bias', 'idt')),
         f'{FITTING}.2.matrix', f'{FITTING}.2.bias']


def fixture(name):
    return json.loads((FIXTURES / name).read_text(encoding='utf-8'))


def state(first, model, step=1):
    """An optimizer state as the trainer writes it."""
    raw = b'OMDADAM2' + struct.pack('<QQ', step, len(first)) + hashlib.sha256(model).digest()
    raw += np.asarray(first, '<f8').tobytes() + np.full(len(first), 0.5, '<f8').tobytes()
    return raw + hashlib.sha256(raw).digest()


class Work(unittest.TestCase):
    def setUp(self):
        place = tempfile.TemporaryDirectory()
        self.addCleanup(place.cleanup)
        self.work = Path(place.name)


class Names(unittest.TestCase):
    def test_the_arrays_of_dpa1_are_deepmd_kits(self):
        cases = fixture('dpa1-gradient-deepmd-reference.json')['cases']
        self.assertEqual(len({case['model'] for case in cases}), 3)
        for case in cases:
            found = gradient.arrays(fixture(case['model']))
            self.assertEqual(len(dict(found)), len(found))
            self.assertEqual(dict(found), {name: np.shape(values) for name, values in case['gradient'].items()}, case['model'])

    def test_the_order_is_the_trainers(self):
        self.assertEqual([name for name, _ in gradient.arrays(fixture('dpa1-doubling-model.native.json'))], ORDER)
        with_bias = [name for name, _ in gradient.arrays(fixture('dpa1-one-side-model.native.json'))]
        self.assertEqual(with_bias[:3], [f'{TYPES}.0.matrix', f'{TYPES}.0.bias', f'{EMBEDDING}.0.matrix'])

    def test_the_nets_of_se_e2_a(self):
        def networks(model):
            names = [name.removeprefix('atomic_model.').split('.layers.')[0] for name, _ in gradient.arrays(model)]
            return list(dict.fromkeys(names))
        embedding, fitting = 'descriptor.sea.filter_layers.networks', 'fitting_net.filter_layers.networks'
        model = fixture('truncation-model.native.json')
        # By center, then neighbor; DeePMD-kit numbers a pair center + types * neighbor.
        self.assertEqual(networks(model), [f'{embedding}.{k}' for k in (0, 2, 1, 3)] + [f'{fitting}.{k}' for k in (0, 1)])
        model['descriptor'].update(type_one_side=True, embedding=[model['descriptor']['embedding'][0]] * 2)
        self.assertEqual(networks(model), [f'{embedding}.{k}' for k in (0, 1)] + [f'{fitting}.{k}' for k in (0, 1)])

    def test_other_descriptors_are_refused(self):
        with self.assertRaisesRegex(SystemExit, "not known here for 'se_e2_r'"):
            gradient.arrays(fixture('se-r-model.native.json'))


class Checkpoint(unittest.TestCase):
    PARAMETERS = [('model.Default.net.matrix', (2, 3)), ('model.Default.compress_data.0', (0,)), ('model.Default.net.bias', (3,))]

    def moments(self, **changed):
        matrix, bias = {'step': 1.0, 'exp_avg': np.arange(6.0).reshape(2, 3)}, {'step': 1.0, 'exp_avg': np.ones(3), **changed}
        return gradient.first_moments(self.PARAMETERS, {'state': {0: matrix, 2: bias}, 'param_groups': [{'params': [0, 1, 2]}]})

    def test_the_moments_get_their_names(self):
        found = self.moments()
        self.assertEqual({name: values.shape for name, values in found.items()}, {'net.matrix': (2, 3), 'net.bias': (3,)})
        self.assertEqual(found['net.matrix'][1, 0], 3.0)

    def test_what_is_no_first_step_in_float64_is_refused(self):
        for reason, changed in (('of step 2', {'step': 2.0}), ('float32', {'exp_avg': np.ones(3, 'f4')}),
                                (r'\(4,\)', {'exp_avg': np.ones(4)})):
            with self.assertRaisesRegex(SystemExit, reason):
                self.moments(**changed)
        with self.assertRaisesRegex(SystemExit, '3 parameters and the model 2'):
            gradient.first_moments(self.PARAMETERS[:2], {'state': {}, 'param_groups': [{'params': [0, 1, 2]}]})


class Request(Work):
    def run_directory(self, record='Step 0: sample system1  frame[2, 0, 3, 1]\n', steps=1, rate=1e-30):
        run = self.work / 'run'
        run.mkdir(exist_ok=True)
        (run / 'input.json').write_text(json.dumps({
            'learning_rate': {'type': 'exp', 'start_lr': rate, 'stop_lr': rate, 'decay_steps': 5000},
            'loss': {'type': 'ener', 'start_pref_e': 0.02, 'limit_pref_e': 1, 'start_pref_f': 1000, 'limit_pref_f': 1,
                     'start_pref_v': 0.02, 'limit_pref_v': 0.02},
            'training': {'numb_steps': steps, 'training_data': {'systems': ['/w/A', '/w/B'], 'batch_size': 4}}}))
        (run / 'Sample_rank_0.txt').write_text(record)
        with (self.work / 'data.jsonl').open('w') as handle:
            # The systems are numbered by name, not by their place in the file.
            for line in ({'kind': 'header', 'header': {'type_map': ['H']}},
                         *({'kind': 'frame', 'data': {'index': n, 'id': name, 'frame': {'x': n}, 'labels': {}}}
                           for n, name in enumerate(f'{system}/{row}' for system in 'BA' for row in range(5)))):
                handle.write(json.dumps(line) + '\n')
        return run

    def request(self, run, out='out'):
        with contextlib.redirect_stdout(io.StringIO()):
            gradient.main(['request', str(run), str(self.work / 'data.jsonl'), str(self.work / out)])
        lines = [json.loads(line) for line in (self.work / out / 'step-1.jsonl').read_text().splitlines()]
        return json.loads((self.work / out / 'request.json').read_text()), lines

    def test_the_request_has_the_frames_of_the_step_and_the_rounded_prefactors(self):
        body, lines = self.request(self.run_directory())
        self.assertEqual([line['kind'] for line in lines], ['header'] + ['frame'] * 4 + ['completed'])
        frames = [line['data'] for line in lines[1:-1]]
        self.assertEqual([(f['index'], f['id'], f['frame']['x']) for f in frames],
                         [(0, 'B/2', 2), (1, 'B/0', 0), (2, 'B/3', 3), (3, 'B/1', 1)])
        self.assertEqual(lines[-1]['frames'], 4)
        rounded = 0.019999999552965164
        self.assertEqual(body['loss'], {'start_pref_e': rounded, 'limit_pref_e': 1.0, 'start_pref_f': 1000.0, 'limit_pref_f': 1.0,
                                        'start_pref_v': rounded, 'limit_pref_v': rounded})
        training = body['training']
        self.assertEqual((training['numb_steps'], training['save_freq'], training['batch_size'], body['precision']),
                         (2, 1, 4, 'float64'))
        self.assertEqual(Path(body['model']), (self.work / 'run/model.native.json').resolve())

    def test_a_short_batch_is_taken_as_it_is(self):
        body, lines = self.request(self.run_directory('Step 0: sample system0  frame[4]\n'))
        self.assertEqual([line['data']['id'] for line in lines[1:-1]], ['A/4'])
        self.assertEqual(body['training']['batch_size'], 1)

    def changed_run(self, section, change):
        run = self.run_directory()
        config = json.loads((run / 'input.json').read_text())
        change(config[section])
        (run / 'input.json').write_text(json.dumps(config))
        return run

    def test_a_prefactor_left_out_is_rounded_too(self):
        body, _ = self.request(self.changed_run('loss', lambda loss: loss.pop('start_pref_e')))
        self.assertEqual(body['loss']['start_pref_e'], 0.019999999552965164)

    def test_a_run_that_is_not_the_first_step_is_refused(self):
        with self.assertRaisesRegex(SystemExit, 'one step and both learning rates'):
            self.request(self.changed_run('learning_rate', lambda rate: rate.update(stop_lr=3e-8)))
        for changed in ({'steps': 2}, {'rate': 1e-12}):
            with self.assertRaisesRegex(SystemExit, 'one step and both learning rates'):
                self.request(self.run_directory(**changed))
        run = self.run_directory('')
        with self.assertRaisesRegex(SystemExit, 'has 0 steps'):
            self.request(run)
        (run / 'Sample_rank_0.txt').unlink()
        with self.assertRaisesRegex(SystemExit, 'SAMPLER_RECORD=1'):
            self.request(run)
        run = self.run_directory()
        (self.work / 'data.jsonl').write_text((self.work / 'data.jsonl').read_text().replace('A/', 'C/'))
        with self.assertRaisesRegex(SystemExit, 'not the same data or order'):
            self.request(run)
        self.assertFalse((self.work / 'out').exists())


class Compare(Work):
    def setUp(self):
        super().setUp()
        case, = (case for case in fixture('dpa1-gradient-deepmd-reference.json')['cases'] if 'doubling' in case['model'])
        self.model = (FIXTURES / case['model']).read_bytes()
        self.gradient = {name: 0.1 * np.array(case['gradient'][name]) for name in ORDER}

    def compare(self, mine=None, theirs=None, raw=None):
        """The exit code, and the verdict on every array that is not the same in both programs."""
        out = self.work / f"out-{len(list(self.work.glob('out-*')))}"
        out.mkdir()
        mine = {**self.gradient, **(mine or {})}
        first = np.concatenate([mine[name].ravel() for name in ORDER])
        (out / 'request.json').write_text(json.dumps({'output': (out / 'model.json').as_posix(), 'loss': {}}))
        (out / 'model.json.step-1').write_bytes(self.model)
        (out / 'model.json.step-1.adam').write_bytes(state(first, self.model) if raw is None else raw)
        np.savez(out / 'moments.npz', **(self.gradient if theirs is None else theirs))
        with contextlib.redirect_stdout(io.StringIO()):
            code = gradient.main(['compare', str(out / 'moments.npz'), str(out)])
        report = json.loads((out / 'gradient.json').read_text())
        self.assertEqual(report['passed'], code == 0)
        self.assertEqual({row['array'] for row in report['arrays']}, set(ORDER) | set(theirs or ()))
        return code, {row['array']: row['verdict'] for row in report['arrays'] if row['verdict'] != 'the same'}

    def test_equal_gradients_pass(self):
        self.assertEqual(self.compare(), (0, {}))
        self.assertEqual(self.compare(mine={name: values * (1 + 1e-10) for name, values in self.gradient.items()}), (0, {}))

    def test_one_array_that_is_off_fails(self):
        types, square, last = ORDER[0], f'{FITTING}.1.matrix', ORDER[-1]
        one_entry = self.gradient[types].copy()
        one_entry[2, 1] += 1e-8 * np.abs(one_entry).max()
        not_a_number = self.gradient[last].copy()
        not_a_number[0] = np.nan
        self.assertEqual(self.gradient[square].shape, (88, 88))
        for name, values in ((last, self.gradient[last] * (1 + 2.2e-8)),  # prefactors that are not rounded
                             (types, one_entry), (types, self.gradient[types].T), (square, self.gradient[square].T),
                             (last, not_a_number)):
            self.assertEqual(self.compare(mine={name: values}), (1, {name: 'DIFFERENT'}))

    def test_an_array_of_one_program_only_fails(self):
        bias = f'{TYPES}.0.bias'  # this model has no use_tebd_bias
        self.assertEqual(self.compare(theirs={**self.gradient, bias: np.ones(4)}), (1, {bias: "not in omniMD's model"}))
        fewer = {name: values for name, values in self.gradient.items() if name != ORDER[3]}
        self.assertEqual(self.compare(theirs=fewer), (1, {ORDER[3]: "not in DeePMD-kit's file"}))
        turned = {**self.gradient, ORDER[1]: self.gradient[ORDER[1]].T}
        self.assertEqual(self.compare(theirs=turned), (1, {ORDER[1]: "DeePMD-kit's has the shape [10, 5]"}))

    def test_an_array_of_zeros(self):
        name = ORDER[0]
        zero = {name: np.zeros_like(self.gradient[name])}
        for mine, theirs in ((zero, None), (None, {**self.gradient, **zero})):
            self.assertEqual(self.compare(mine, theirs), (1, {name: 'zero in one program only'}))
        self.assertEqual(self.compare(zero, {**self.gradient, **zero}), (0, {name: 'zero in both programs'}))
        nothing = {name: np.zeros_like(values) for name, values in self.gradient.items()}
        self.assertEqual(self.compare(nothing, nothing)[0], 1)

    def test_only_the_state_of_step_1_of_this_model_is_read(self):
        first = np.concatenate([self.gradient[name].ravel() for name in ORDER])
        good = state(first, self.model)
        for reason, raw in (('damaged', good[:-1]), ('damaged', good[:100] + bytes([good[100] ^ 1]) + good[101:]),
                            ('damaged', b'OMDADAM2'),
                            ('second version', b'OMDADAM1' + good[8:]), ('of step 2', state(first, self.model, 2)),
                            ('another model file', state(first, b'{}')), ('number of parameters', state(first[:-1], self.model))):
            with self.assertRaisesRegex(SystemExit, reason):
                self.compare(raw=raw)


if __name__ == '__main__':
    unittest.main()
