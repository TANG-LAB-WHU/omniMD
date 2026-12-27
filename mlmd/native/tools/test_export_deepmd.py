"""Tests of the way back to DeepMD-kit, without DeepMD-kit:

    python -m unittest discover -s mlmd/native/tools -p "test_*.py"

`check_export_deepmd.py` holds the same to DeepMD-kit itself. The tests of files
need h5py (.dp) and PyYAML (.yaml) and are skipped without them.
"""
from contextlib import redirect_stderr, redirect_stdout
from copy import deepcopy
import importlib.util
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parent))
import convert_deepmd
import export_deepmd
from convert_deepmd import ConversionError, convert, load_data
from export_deepmd import canonical, difference, export, save_data

FIXTURES = Path(__file__).resolve().parents[1] / 'fixtures'
SE_A, SE_A_TIMESTEPS = 'truncation-model.native.json', 'full-tanh-v1.json'
MODELS = [SE_A, SE_A_TIMESTEPS, 'se-r-model.native.json', 'se-r-tight-model.native.json',
          'se-e3-model.native.json', 'se-e3-tight-model.native.json', 'hybrid-model.native.json',
          'hybrid-tight-model.native.json', *(f'dpa1-{name}-model.native.json' for name in ('one-side', 'two-side', 'tight', 'doubling'))]
DPA1, DPA1_TWO_SIDE = 'dpa1-one-side-model.native.json', 'dpa1-two-side-model.native.json'
needs = lambda module: unittest.skipUnless(importlib.util.find_spec(module), f'needs {module}')


def native(name):
    return json.loads((FIXTURES / name).read_text(encoding='utf-8'))


def bits(tree):
    """The tree with every float spelled out, so that == compares bits (0.0 is not -0.0)."""
    if isinstance(tree, dict): return {k:bits(v) for k,v in tree.items()}
    if isinstance(tree, list): return [bits(v) for v in tree]
    return tree.hex() if isinstance(tree, float) else tree


def run(module, *args):
    """What the command line returns, prints and complains about."""
    out, err = io.StringIO(), io.StringIO()
    with mock.patch.object(sys, 'argv', ['tool', *map(str, args)]), redirect_stdout(out), redirect_stderr(err):
        code = module.main()
    return code, out.getvalue(), err.getvalue()


class RoundTrip(unittest.TestCase):
    def test_native_models_come_back_bit_for_bit(self):
        for name in MODELS:
            with self.subTest(name):
                model = native(name)
                back = convert(export(model), 'dpmodel')
                self.assertEqual(bits(canonical(back)), bits(canonical(model)))

    @needs('yaml')
    def test_a_file_of_deepmd_comes_back(self):
        """A model DeepMD-kit wrote, converted and exported, against the file itself. What
        differs is named here; everything else is the same, every float bit for bit."""
        source = load_data(FIXTURES / 'deepmd-3.1.3-interchange.yaml')
        shortest = convert_deepmd.shortest_distance(source)
        self.assertEqual(shortest, 0.9)
        model = convert(source, 'dpmodel')
        self.assertEqual([part['kind'] for part in model['descriptor']['list']], ['se_e2_a', 'se_e2_a', 'se_e2_r', 'se_e3'])
        back = export(model, shortest)
        self.assertEqual(convert_deepmd.shortest_distance(back), shortest)
        expected = deepcopy(source['model'])
        three_body = expected['descriptor']['list'][3]
        # se_e3: the net at (t, u) = (1, 0) and the radial statistics are never read. The
        # source has that net as it was drawn, the export writes zeros.
        unread = lambda model: model['descriptor']['list'][3]['embeddings']['networks'][1]['layers']
        for l, zero in zip(unread(expected), unread(back['model'])):
            for key, value in l['@variables'].items():
                if value is None: continue
                cleared = zero['@variables'][key]['value']
                self.assertFalse(any(sum(cleared, []) if key == 'w' else cleared))
                self.assertNotEqual(value['value'], cleared)
                value['value'] = cleared
        for center in range(2):
            for slot in range(2):
                three_body['@variables']['davg']['value'][center][slot][0] = 0.0
                std = three_body['@variables']['dstd']['value'][center][slot]
                std[0] = std[1]
        self.assertIsNone(difference(bits(expected), bits(back['model'])))
        # The section DeepMD-kit builds the model from again: what the source's says, but the seeds.
        ours, theirs = back['model_def_script'], source['model_def_script']
        self.assertEqual(ours['type_map'], theirs['type_map'])
        for mine, part in zip([*ours['descriptor']['list'], ours['fitting_net']],
                              [*theirs['descriptor']['list'], theirs['fitting_net']]):
            self.assertEqual({k:mine[k] for k in part if k != 'seed'}, {k:v for k,v in part.items() if k != 'seed'})

    @needs('yaml')
    def test_dpa1_files_of_deepmd_come_back(self):
        """Two dpa1 models DeepMD-kit wrote, against the exported ones: the same but for one
        option without an effect, for which DeepMD-kit's Python class has another default than its input files."""
        for name in ('one-side', 'two-side'):
            with self.subTest(name):
                source = load_data(FIXTURES / f'dpa1-{name}-deepmd-3.1.3.yaml')
                back = export(convert(source, 'dpmodel'))
                expected = deepcopy(source['model'])
                d, f = expected['descriptor'], expected['fitting']
                self.assertIs(d['smooth_type_embedding'], True)
                d['smooth_type_embedding'] = False
                # The bias goes from the fitting to the model.
                self.assertFalse(any(b for b, in expected['@variables']['out_bias']['value'][0]))
                expected['@variables']['out_bias']['value'] = [deepcopy(f['@variables']['bias_atom_e']['value'])]
                f['@variables']['bias_atom_e']['value'] = [[0.0] for _ in expected['type_map']]
                self.assertIsNone(difference(bits(expected), bits(back['model'])))
                ours, theirs = back['model_def_script'], source['model_def_script']
                self.assertEqual(ours['type_map'], theirs['type_map'])
                for key in ('descriptor', 'fitting_net'):
                    self.assertEqual({k:ours[key][k] for k in theirs[key] if k != 'seed'}, {k:v for k,v in theirs[key].items() if k != 'seed'})
                # Every option of the descriptor is in the section too: the frozen model is built from it.
                missing = {k for k in d if k[0] != '@'} - set(ours['descriptor'])
                self.assertEqual(missing, {'attention_layers', 'embeddings', 'env_mat', 'ntypes', 'spin', 'temperature', 'type_embedding', 'type_map'})
                self.assertEqual({k:v for k,v in ours['descriptor'].items() if k != 'sel'}, {k:back['model']['descriptor'][k] for k in ours['descriptor'] if k != 'sel'})

    def test_two_biases_come_back_as_their_sum(self):
        source = export(native(SE_A))
        source['model']['fitting']['@variables']['bias_atom_e']['value'] = [[0.1], [0.7]]
        source['model']['@variables']['out_bias']['value'] = [[[0.2], [-0.3]]]
        back = export(convert(source, 'dpmodel'))['model']
        self.assertEqual(back['@variables']['out_bias']['value'], [[[0.1+0.2], [0.7-0.3]]])
        self.assertEqual(back['fitting']['@variables']['bias_atom_e']['value'], [[0.0], [0.0]])

    def test_pair_order(self):
        """The net of central type 1 and neighbor type 0 is DeepMD's number 1, of (0, 1) number 2."""
        model = native(SE_A)
        table = model['descriptor']['embedding']
        self.assertNotEqual(table[1][0], table[0][1])
        nets = export(model)['model']['descriptor']['embeddings']['networks']
        for index, net in enumerate((table[0][0], table[1][0], table[0][1], table[1][1])):
            self.assertEqual(nets[index]['layers'][1]['@variables']['w']['value'], net['layers'][1]['weights'])

    def test_one_side(self):
        model = native(SE_A)
        d = model['descriptor']
        d['embedding'][1] = deepcopy(d['embedding'][0])
        # Alike by chance: still a net per pair. Marked: one per neighbor type.
        for mark, ndim, count in ((False, 2, 4), (True, 1, 2)):
            d['type_one_side'] = mark
            data = export(model)
            out = data['model']['descriptor']
            self.assertEqual((out['type_one_side'], out['embeddings']['ndim'], len(out['embeddings']['networks'])), (mark, ndim, count))
            self.assertIs(data['model_def_script']['descriptor']['type_one_side'], mark)


class Definition(unittest.TestCase):
    def test_says_what_the_networks_are(self):
        """dp compress builds the networks again from this section alone."""
        plain, timesteps = export(native(SE_A)), export(native(SE_A_TIMESTEPS))
        d = plain['model_def_script']['descriptor']
        self.assertEqual({k:d[k] for k in ('type', 'rcut', 'rcut_smth', 'sel', 'neuron', 'axis_neuron', 'resnet_dt',
                                           'type_one_side', 'activation_function', 'precision', 'exclude_types', 'env_protection')},
                         {'type':'se_e2_a', 'rcut':4.0, 'rcut_smth':0.5, 'sel':[4, 6], 'neuron':[4, 8], 'axis_neuron':2, 'resnet_dt':False,
                          'type_one_side':False, 'activation_function':'tanh', 'precision':'float64', 'exclude_types':[], 'env_protection':0.0})
        self.assertEqual(plain['model_def_script']['fitting_net'],
                         {'type':'ener', 'neuron':[8, 8], 'resnet_dt':True, 'activation_function':'tanh', 'precision':'float64'})
        self.assertIs(timesteps['model_def_script']['descriptor']['resnet_dt'], True)
        model = native(SE_A)
        for nets, act in ((sum(model['descriptor']['embedding'], []), 'softplus'), (model['fitting'], 'sigmoid')):
            for net in nets:
                for l in net['layers']:
                    if len(l['bias']) > 1: l['activation'] = act
        data = export(model)
        self.assertEqual(data['model_def_script']['descriptor']['activation_function'], 'softplus')
        self.assertEqual(data['model_def_script']['fitting_net']['activation_function'], 'sigmoid')


class Refusals(unittest.TestCase):
    def refused(self, name, mutate, message, **options):
        model = native(name)
        mutate(model)
        with self.assertRaises(ConversionError) as caught: export(model, **options)
        self.assertIn(message, str(caught.exception))

    def test_networks_deepmd_does_not_build(self):
        net = lambda m, i=0, j=0: m['descriptor']['embedding'][i][j]['layers']
        fit = lambda m, i=0: m['fitting'][i]['layers']
        def every(key, value):
            def mutate(m):
                for row in m['descriptor']['embedding']:
                    for n in row: n['layers'][1][key] = value
            return mutate
        cases = [
            ('residual missing', SE_A, every('residual', 'none'), "DeepMD-kit has 'concat2' there"),
            ('fitting residual missing', SE_A, lambda m: fit(m)[1].update(residual='none'), "DeepMD-kit has 'identity' there"),
            ('timestep without residual', SE_A, lambda m: fit(m)[0].update(timestep=[1.0]*8), 'a timestep without a residual'),
            ('timestep in one network', SE_A, lambda m: net(m)[1].update(timestep=[1.0]*8), 'resnet_dt'),
            ('timestep in one fitting', SE_A, lambda m: fit(m, 1)[1].update(timestep=None), 'resnet_dt'),
            ('two activations in a network', SE_A, lambda m: net(m)[0].update(activation='sigmoid'), 'one activation for all hidden layers'),
            ('two activations in the table', SE_A, lambda m: [l.update(activation='sigmoid') for l in net(m, 1, 0)], 'same widths and activation'),
            ('two activations in the fittings', SE_A, lambda m: [l.update(activation='sigmoid') for l in fit(m, 1)[:2]], 'same widths and activation'),
            ('an activation DeepMD-kit lacks here', SE_A, lambda m: net(m)[0].update(activation='relu'), "unsupported activation 'relu'"),
            ('activated output', SE_A, lambda m: fit(m)[2].update(activation='tanh'), 'output layer must be scalar and linear'),
            ('fitting without hidden layers', SE_A, lambda m: m['fitting'][0].update(layers=fit(m)[2:]), 'expected hidden layers and an output layer'),
            ('timesteps in some layers', 'synthetic-v1.json', lambda m: None, 'resnet_dt'),
        ]
        for case, name, mutate, message in cases:
            with self.subTest(case): self.refused(name, mutate, message)
        def narrower(m):
            layers = net(m, 1, 1)
            layers[0].update(weights=[layers[0]['weights'][0][:3]], bias=layers[0]['bias'][:3])
            layers[1].update(weights=layers[1]['weights'][:3], residual='none')
        with self.subTest('two widths'): self.refused(SE_A, narrower, 'same widths and activation')

    def test_descriptors(self):
        d = lambda m: m['descriptor']
        part = lambda m, i: m['descriptor']['list'][i]
        r, e3, hybrid = 'se-r-model.native.json', 'se-e3-model.native.json', 'hybrid-model.native.json'
        cases = [
            ('se_e2_r with a net per pair', r, lambda m: d(m).pop('type_one_side'), 'se_e2_r with a net per pair of types is unsupported'),
            ('one-sided rows that differ', SE_A, lambda m: d(m).update(type_one_side=True), 'differ between central types'),
            ('one-sided se_e3', e3, lambda m: d(m).update(type_one_side=True), 'does not apply to se_e3'),
            ('asymmetric se_e3', e3, lambda m: d(m)['embedding'][0].__setitem__(1, d(m)['embedding'][0][0]), 'the same in either order'),
            ('axis neurons of se_e3', e3, lambda m: d(m).update(axis_neuron=2), 'has no axis neurons'),
            ('radial statistics of se_e3', e3, lambda m: d(m)['normalization'][1]['mean'].__setitem__(0, 0.1), 'model.descriptor.normalization[1].mean[0]'),
            ('radial width of se_e3', e3, lambda m: d(m)['normalization'][1]['std'].__setitem__(0, 0.3), 'model.descriptor.normalization[1].std[0]'),
            ('direction statistics of se_e2_r', r, lambda m: d(m)['normalization'][0].update(std=[0.3, 0.5, 0.5, 0.5]), 'model.descriptor.normalization[0].std[1]'),
            ('anisotropic statistics', SE_A, lambda m: d(m)['normalization'][0]['std'].__setitem__(2, 0.7), 'isotropic'),
            ('zero width', SE_A, lambda m: d(m)['normalization'][0].update(std=[0.0]*4), 'isotropic'),
            ('smoothing beyond the cutoff', SE_A, lambda m: d(m).update(rcut_smth=5.0), 'invalid cutoff/smoothing radii'),
            ('sel of another length', SE_A, lambda m: d(m)['sel'].pop(), 'expected a capacity per type'),
            ('axis wider than the network', SE_A, lambda m: d(m).update(axis_neuron=9), 'axis_neuron'),
            ('unknown field', SE_A, lambda m: d(m).update(exclude_types=[[0, 1]]), "unsupported fields ['exclude_types']"),
            ('a list outside a hybrid', SE_A, lambda m: d(m).update(list=[deepcopy(d(m))]), 'only a hybrid has a list'),
            ('hybrid in a hybrid', hybrid, lambda m: part(m, 0).update(kind='hybrid'), 'no hybrid or dpa1 in a hybrid'),
            ('dpa1 in a hybrid', hybrid, lambda m: part(m, 0).update(kind='dpa1'), 'no hybrid or dpa1 in a hybrid'),
            ('hybrid with another cutoff than its parts', hybrid, lambda m: d(m).update(rcut=9.0), 'model.descriptor.rcut'),
            ('hybrid with other slots than its parts', hybrid, lambda m: d(m)['sel'].__setitem__(1, 99), 'model.descriptor.sel[1]'),
            ('empty hybrid', hybrid, lambda m: d(m).update(list=[]), 'expected 1 to 16 descriptors'),
            ('no slots for a type in se_e2_r', r, lambda m: d(m)['sel'].__setitem__(1, 0), 'descriptor.sel: no capacity for'),
            ('no slots for a type in se_e3', e3, lambda m: d(m)['sel'].__setitem__(0, 0), 'descriptor.sel: no capacity for'),
            ('no slots for a type in a part of a hybrid', hybrid, lambda m: part(m, 2)['sel'].__setitem__(2, 0), 'descriptor.list[2].sel: no capacity for'),
            ('refusal inside a hybrid', hybrid, lambda m: part(m, 1).pop('type_one_side'), 'descriptor.list[1]: se_e2_r'),
        ]
        for case, name, mutate, message in cases:
            with self.subTest(case): self.refused(name, mutate, message)

    def test_dpa1(self):
        d = lambda m: m['descriptor']
        types = lambda m: d(m)['type_embedding']['layers']
        cases = [
            ('attention layers', DPA1, lambda m: d(m).update(attn_layer=2), 'only attn_layer 0'),
            ('false for no attention layers', DPA1, lambda m: d(m).update(attn_layer=False), 'only attn_layer 0'),
            ('another input mode', DPA1, lambda m: d(m).update(tebd_input_mode='strip'), 'only attn_layer 0 with tebd_input_mode "concat"'),
            ('unknown field', DPA1, lambda m: d(m).update(smooth_type_embedding=True), "unsupported fields ['smooth_type_embedding']"),
            ('missing field', DPA1, lambda m: d(m).pop('attn_layer'), "missing fields ['attn_layer']"),
            ('format of another descriptor', DPA1, lambda m: m.update(format='omnimd-native-se-e2-a'), 'unsupported native format'),
            ('slots per type', DPA1, lambda m: d(m).update(sel=[9, 9, 9]), 'expected one capacity'),
            ('a mean other than zero', DPA1, lambda m: d(m)['normalization'][1]['mean'].__setitem__(0, 0.1), 'set_davg_zero'),
            ('anisotropic statistics', DPA1, lambda m: d(m)['normalization'][0]['std'].__setitem__(2, 0.7), 'isotropic'),
            ('statistics of a type missing', DPA1, lambda m: d(m)['normalization'].pop(), 'expected an entry per type'),
            ('axis wider than the network', DPA1, lambda m: d(m).update(axis_neuron=13), 'axis_neuron'),
            ('axis that is no number', DPA1, lambda m: d(m).update(axis_neuron='3'), 'axis_neuron'),
            ('nets for the other sidedness', DPA1, lambda m: d(m).update(type_one_side=False), 'expected shape'),
            ('a fitting net for the other output', DPA1, lambda m: d(m).update(concat_output_tebd=True), 'expected shape'),
            ('a fitting net per type', DPA1, lambda m: m.update(fitting=[m['fitting']]*3), 'fitting'),
            ('a bias of the types that is not used', DPA1, lambda m: d(m).update(use_tebd_bias=False), 'model.descriptor.type_embedding.layers[0].bias[0]'),
            ('types through tanh', DPA1, lambda m: types(m)[0].update(activation='tanh'), 'one linear layer'),
            ('two layers for the types', DPA1_TWO_SIDE, lambda m: types(m).append({'weights':[[0.0]*8]*8, 'bias':[0.0]*8, 'activation':'linear', 'residual':'identity'}), 'one linear layer'),
            ('timestep in the types', 'dpa1-doubling-model.native.json', lambda m: types(m)[0].update(timestep=[1.0]*4), 'one linear layer'),
            ('residual missing in the types', 'dpa1-doubling-model.native.json', lambda m: types(m)[0].update(residual='none'), "DeepMD-kit has 'identity' there"),
            ('residual missing', DPA1, lambda m: d(m)['embedding']['layers'][1].update(residual='none'), "DeepMD-kit has 'concat2' there"),
            ('timestep in one layer of the fitting net', 'dpa1-doubling-model.native.json', lambda m: m['fitting']['layers'][1].update(timestep=None), 'resnet_dt'),
        ]
        for case, name, mutate, message in cases:
            with self.subTest(case): self.refused(name, mutate, message)

    def test_no_slots_for_a_type_in_se_e2_a(self):
        """Not refused, alone or in a hybrid: DeepMD-kit evaluates it."""
        model, hybrid = native(SE_A), native('hybrid-model.native.json')
        model['descriptor']['sel'][1] = 0
        self.assertEqual(export(model)['model']['descriptor']['sel'], [4, 0])
        parts = hybrid['descriptor']['list']
        self.assertEqual(parts[0]['kind'], 'se_e2_a')
        parts[0]['sel'][1] = 0
        hybrid['descriptor']['sel'] = [max(p['sel'][t] for p in parts) for t in range(3)]
        self.assertEqual(export(hybrid)['model']['descriptor']['list'][0]['sel'], parts[0]['sel'])

    def test_models(self):
        weights = lambda m: m['fitting'][1]['layers'][0]['weights']
        cases = [
            ('format of another descriptor', lambda m: m.update(format='omnimd-native-se-e3'), 'unsupported native format'),
            ('version', lambda m: m.update(version=2), 'only version 1'),
            ('precision', lambda m: m.update(precision='float32'), 'only float64'),
            ('units', lambda m: m.update(units='HartreeBohr'), 'only EvAngstrom'),
            ('unknown field', lambda m: m.update(fparam=1), "unsupported fields ['fparam']"),
            ('missing field', lambda m: m.pop('atom_energy_bias'), "missing fields ['atom_energy_bias']"),
            ('type that is no element', lambda m: m['type_map'].__setitem__(0, 'Q'), 'type_map'),
            ('bias of another length', lambda m: m['atom_energy_bias'].pop(), 'expected an entry per type'),
            ('a weight that is no number', lambda m: weights(m)[0].__setitem__(0, float('nan')), 'finite'),
            ('a short row of weights', lambda m: weights(m)[3].pop(), 'fitting networks[1].layer[0].w: expected shape'),
            ('fitting of another input width', lambda m: weights(m).pop(), 'fitting networks[1].layer[0].w: expected shape'),
        ]
        for case, mutate, message in cases:
            with self.subTest(case): self.refused(SE_A, mutate, message)
        for distance in (0.0, -1.0, 4.0, float('nan'), float('inf')):
            with self.subTest(distance=distance): self.refused(SE_A, lambda m: None, 'min_nbor_dist', min_nbor_dist=distance)


class Files(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.folder = Path(folder.name)

    def through(self, suffix):
        for name in MODELS:
            with self.subTest(name):
                target, back = self.folder / (name + suffix), self.folder / (name + '.back.json')
                code, out, err = run(export_deepmd, FIXTURES / name, target, '--min-nbor-dist', '0.85')
                # doubling: its fitting net starts with twice the width of its input, too.
                lines = 1 if name == SE_A_TIMESTEPS else name.startswith('dpa1') + ('doubling' in name)
                self.assertEqual((code, 'do not compress' in err, 'takes no dpa1 model' in err, 'to .pb' in err, len(err.splitlines())),
                                 (0, name == SE_A_TIMESTEPS, name.startswith('dpa1'), 'doubling' in name, lines))
                self.assertEqual(json.loads(out)['min_nbor_dist'], 0.85)
                code, out, err = run(convert_deepmd, target, back, '--units', 'EvAngstrom', '--geometry', 'dpmodel')
                self.assertEqual((code, err), (0, ''))
                self.assertEqual(json.loads(out)['min_nbor_dist'], 0.85)
                self.assertEqual(bits(canonical(json.loads(back.read_text()))), bits(canonical(native(name))))

    @needs('h5py')
    def test_dp(self): self.through('.dp')

    @needs('yaml')
    def test_yaml(self): self.through('.yaml')

    def test_nothing_is_overwritten_or_left_behind(self):
        for suffix, module in (('.dp', 'h5py'), ('.yaml', 'yaml')):
            if not importlib.util.find_spec(module): continue
            taken = self.folder / ('taken' + suffix)
            taken.write_text('mine')
            code, out, err = run(export_deepmd, FIXTURES / SE_A, taken)
            self.assertEqual((code, out, taken.read_text()), (1, '', 'mine'))
            self.assertIn('exists already', err)
            with self.assertRaises(OSError): save_data(export(native(SE_A)), taken)
            self.assertEqual(taken.read_text(), 'mine')
            refused = self.folder / ('refused' + suffix)
            code, out, err = run(export_deepmd, FIXTURES / 'synthetic-v1.json', refused)
            self.assertEqual((code, out, refused.exists()), (1, '', False))
            self.assertIn('export failed: descriptor: DeepMD-kit has a timestep', err)
        twice = self.folder / 'twice.json'
        twice.write_text((FIXTURES / SE_A).read_text(encoding='utf-8').replace('{', '{"precision": "float32",', 1), encoding='utf-8')
        code, out, err = run(export_deepmd, twice, self.folder / 'model.dp')
        self.assertEqual((code, out), (1, ''))
        self.assertIn("duplicate key 'precision'", err)
        code, out, err = run(export_deepmd, FIXTURES / SE_A, self.folder / 'model.pth')
        self.assertEqual((code, out), (1, ''))
        self.assertIn('supported outputs are .dp, .yaml and .yml', err)
        self.assertEqual({p.stem for p in self.folder.iterdir()} - {'taken', 'twice'}, set())

    @needs('h5py')
    def test_a_failed_write_leaves_no_file(self):
        target = self.folder / 'broken.dp'
        data = export(native(SE_A))
        data['model']['rcond'] = float('nan')
        with self.assertRaises(ValueError): save_data(data, target)
        self.assertFalse(target.exists())

    @needs('yaml')
    def test_a_failed_yaml_write_leaves_no_file(self):
        """A disk that is full after a part of the text: no file, and the next attempt works."""
        target, real, left = self.folder / 'model.yaml', Path.open, []
        def full(path, mode='r', *args, **options):
            out = real(path, mode, *args, **options)
            if mode != 'x': return out
            write = out.write
            def some(text):
                write(text[:20000])
                out.flush()
                left.append(target.stat().st_size)
                raise OSError(28, 'No space left on device')
            out.write = some
            return out
        with mock.patch.object(Path, 'open', full): code, out, err = run(export_deepmd, FIXTURES / SE_A, target)
        self.assertEqual((code, out, left, target.exists()), (1, '', [20000], False))
        self.assertIn('export failed: [Errno 28] No space left on device', err)
        self.assertEqual(run(export_deepmd, FIXTURES / SE_A, target)[0], 0)

    @needs('yaml')
    def test_warns_of_the_tensorflow_backend(self):
        """Its fitting net has a residual between hidden layers of one width only."""
        def fitted(widths, timesteps):
            """SE_A, whose descriptor has 16 components, with fitting nets of these hidden widths."""
            layers = [{'weights':[[0.1]*no]*ni, 'bias':[0.1]*no, 'activation':'tanh',
                       'residual':{ni:'identity', 2*ni:'concat2'}.get(no, 'none')} for ni, no in zip([16, *widths], widths)]
            for l in layers:
                if timesteps and l['residual'] != 'none': l['timestep'] = [0.5]*len(l['bias'])
            layers.append({'weights':[[0.1]]*widths[-1], 'bias':[0.1], 'activation':'linear', 'residual':'none'})
            return {**native(SE_A), 'fitting':[{'layers':layers}]*2}
        source = self.folder / 'model.json'
        for widths, warned in (([16, 16], True), ([16], True), ([32, 32], True), ([8, 16], True), ([24, 24, 48], True),
                               ([8, 8], False), ([24, 24, 24], False), ([24, 12], False), ([8], False), ([48, 48], False)):
            for timesteps in (False, True):
                with self.subTest(widths=widths, timesteps=timesteps):
                    source.write_text(json.dumps(fitted(widths, timesteps)))
                    code, _, err = run(export_deepmd, source, self.folder / f'{widths}-{timesteps}.yaml', '--min-nbor-dist', '0.85')
                    self.assertEqual((code, 'do not convert this model to .pb' in err, len(err.splitlines())), (0, warned, int(warned)))

    @needs('yaml')
    def test_says_when_compression_will_need_the_data(self):
        code, _, err = run(export_deepmd, FIXTURES / SE_A, self.folder / 'model.yaml')
        self.assertEqual(code, 0)
        self.assertIn('no --min-nbor-dist', err)


if __name__ == '__main__':
    unittest.main()
