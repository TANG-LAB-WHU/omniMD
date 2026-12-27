"""Tests of the converter for DPA-1 without attention layers, without DeepMD-kit:

    python -m unittest discover -s mlmd/native/tools -p "test_*.py"

`dpa1-<name>-deepmd-3.1.3.yaml` are files DeePMD-kit wrote (`make_dpa1_fixture.py`).
"""
from copy import deepcopy
import importlib.util
import json
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parent))
from convert_deepmd import ConversionError, convert, load_data

FIXTURES = Path(__file__).resolve().parents[1] / 'fixtures'


def written(name):
    """What DeePMD-kit wrote, without the aliases of the YAML text, so that a change stays where it is made."""
    return json.loads(json.dumps(load_data(FIXTURES / f'dpa1-{name}-deepmd-3.1.3.yaml')))


@unittest.skipUnless(importlib.util.find_spec('yaml'), 'needs yaml')
class Dpa1(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = written('one-side')

    def test_the_files_of_deepmd_kit_become_the_fixtures(self):
        """One-sided with a bias in the type embedding; two-sided with the type of the center in the fitting net."""
        for name, options in (('one-side', (True, False, True)), ('two-side', (False, True, False))):
            with self.subTest(name):
                expected = json.loads((FIXTURES / f'dpa1-{name}-model.native.json').read_text(encoding='utf-8'))
                self.assertEqual(convert(written(name), 'dpmodel'), expected)
                d = expected['descriptor']
                self.assertEqual((d['type_one_side'], d['concat_output_tebd'], d['use_tebd_bias']), options)

    def test_only_the_sum_of_sel_counts(self):
        data = deepcopy(self.data)
        d = data['model']['descriptor']
        d['sel'] = [d['sel'][0] - 5, 5]
        self.assertEqual(convert(data, 'dpmodel')['descriptor']['sel'], [27])

    def test_other_models_are_refused(self):
        d = lambda m: m['descriptor']
        davg = lambda m: d(m)['@variables']['davg']['value']
        dstd = lambda m: d(m)['@variables']['dstd']['value']
        cases = [
            ('attention layers', lambda m: d(m).update(attn_layer=2), 'attn_layer 2: attention layers are unsupported'),
            ('attention layers in their own part', lambda m: d(m)['attention_layers'].update(layer_num=1), 'attention layers are unsupported'),
            ('a net of the types beside the embedding net', lambda m: d(m).update(tebd_input_mode='strip'), 'tebd_input_mode'),
            ('electron configurations', lambda m: d(m).update(use_econf_tebd=True), 'use_econf_tebd'),
            ('a mask by type', lambda m: d(m).update(attn_mask=True), 'attn_mask'),
            ('a mean, whatever set_davg_zero says', lambda m: davg(m)[1][3].__setitem__(0, 0.1), 'set_davg_zero'),
            ('a width that depends on the slot', lambda m: dstd(m)[1][3].__setitem__(0, 0.9), 'nonuniform per-slot'),
            ('excluded pairs', lambda m: d(m).update(exclude_types=[[0, 1]]), 'exclusions'),
            ('float32', lambda m: d(m).update(precision='float32'), 'float64'),
            ('another bias flag than the type embedding', lambda m: d(m).update(use_tebd_bias=False), 'conflicts with the descriptor'),
            ('two-sided with one-sided nets', lambda m: d(m).update(type_one_side=False), 'embedding'),
            ('another number of components', lambda m: d(m).update(concat_output_tebd=True), 'fitting descriptor size mismatch'),
            ('a fitting net per type', lambda m: m['fitting'].update(mixed_types=False), 'mixed_types=False'),
            ('an unknown field', lambda m: d(m).update(new_option=1), 'new_option'),
        ]
        for case, change, message in cases:
            with self.subTest(case):
                data = deepcopy(self.data)
                change(data['model'])
                with self.assertRaises(ConversionError) as caught: convert(data, 'dpmodel')
                self.assertIn(message, str(caught.exception))
        with self.assertRaises(ConversionError) as caught: convert(deepcopy(self.data), 'tensorflow')
        self.assertIn('--geometry dpmodel only', str(caught.exception))

    def test_the_options_of_the_absent_attention_layers_change_nothing(self):
        data = deepcopy(self.data)
        d = data['model']['descriptor']
        d.update(attn=64, attn_dotr=False, scaling_factor=2.0, normalize=False, temperature=3.0, trainable_ln=False,
                 ln_eps=1e-2, smooth_type_embedding=False)
        self.assertEqual(convert(data, 'dpmodel'), convert(deepcopy(self.data), 'dpmodel'))


if __name__ == '__main__':
    unittest.main()
