"""omnimd-native v1 model -> DeepMD-kit 3.1.3 .dp/.yaml: the way back from
convert_deepmd.py, for se_e2_a, se_e2_r, se_e3, hybrids of them, and dpa1
without attention layers.

Writes DeepMD-kit's own interchange format. DeepMD-kit then makes the frozen
model that LAMMPS loads, and compresses it (which of them to give to LAMMPS:
CONVERSION.md, "Faults of DeePMD-kit 3.1.3 to know about"):

    python export_deepmd.py model.native.json model.dp --min-nbor-dist 0.85
    dp convert-backend model.dp graph.pth
    dp --pt compress -i graph.pth -o graph-compress.pth

Reads and writes data only: no DeepMD-kit, no checkpoints, no pickle. .dp
requires h5py, .yaml/.yml requires PyYAML, as in the importer. What DeepMD-kit
cannot express is refused, and the importer must turn the result into the native
model again before anything is written.
"""
import argparse
import datetime
import hashlib
import json
import math
import sys
from pathlib import Path

from convert_deepmd import ConversionError, convert, fields, need, unique

# descriptor.kind of the native model: its format, DeepMD's serialized type, and the
# name of the descriptor in an input script.
KINDS = {'se_e2_a': ('omnimd-native-se-e2-a', 'se_e2_a', 'se_e2_a'),
         'se_e2_r': ('omnimd-native-se-e2-r', 'se_r', 'se_e2_r'),
         'se_e3': ('omnimd-native-se-e3', 'se_e3', 'se_e3'),
         'hybrid': ('omnimd-native-hybrid', 'hybrid', 'hybrid'),
         'dpa1': ('omnimd-native-dpa1', 'dpa1', 'dpa1')}


def ndarray(value):
    """A float64 array as the importer's `load_data` returns it."""
    return {'@class':'np.ndarray', '@is_variable':True, '@version':1, 'dtype':'float64', 'value':value}


def nested(value, where):
    """Nested lists of numbers with every number a float; shapes are checked by the importer."""
    if isinstance(value, list): return [nested(v, where) for v in value]
    need(type(value) in (int, float) and math.isfinite(value), f'{where}: expected finite numbers')
    return float(value)


def architecture(nets, fitting, where):
    """The hidden widths, the activation and `resnet_dt` that all of these native
    networks share. DeepMD-kit builds the networks of a descriptor, and of a
    fitting, from these three alone, and builds them again when it compresses a
    frozen model, so a network they do not describe must not be written."""
    found, timesteps = None, set()
    for name, net in nets:
        at = f'{where}{name}'
        fields(net, 'layers', at)
        layers = net['layers']
        need(isinstance(layers, list) and len(layers) > int(fitting), f'{at}: expected {"hidden layers and an output layer" if fitting else "layers"}')
        widths, activations = [], []
        for i, l in enumerate(layers):
            spot = f'{at} layer {i}'
            fields(l, 'weights bias activation residual', spot, ('timestep',))
            need(isinstance(l['weights'], list) and l['weights'] and isinstance(l['bias'], list) and l['bias'], f'{spot}: malformed weights or bias')
            ni, no = len(l['weights']), len(l['bias'])
            need(l['activation'] in ('linear', 'tanh', 'sigmoid', 'softplus'), f'{spot}: unsupported activation {l["activation"]!r}')
            dt = l.get('timestep')
            if fitting and i == len(layers)-1:
                need(no == 1 and l['activation'] == 'linear' and l['residual'] == 'none' and dt is None,
                     f'{spot}: the output layer must be scalar and linear, with no residual or timestep')
                continue
            skip = 'identity' if ni == no else 'concat2' if 2*ni == no else 'none'
            need(l['residual'] == skip,
                 f'{spot}: residual {l["residual"]!r} from {ni} to {no} neurons is unsupported: DeepMD-kit has {skip!r} there, always')
            need(dt is None or skip != 'none',
                 f'{spot}: a timestep without a residual is unsupported: DeepMD-kit has none from {ni} to {no} neurons')
            if skip != 'none': timesteps.add(dt is not None)
            widths.append(no); activations.append(l['activation'])
        need(len(set(activations)) == 1, f'{at}: DeepMD-kit has one activation for all hidden layers, not {activations}')
        need(found is None or found == (widths, activations[0]),
             f'{at}: DeepMD-kit has the same widths and activation in all networks of a descriptor or fitting: {(widths, activations[0])} against {found}')
        found = widths, activations[0]
    need(len(timesteps) < 2, f'{where}: DeepMD-kit has a timestep in every residual layer or in none (resnet_dt), not in some')
    return {'neuron':found[0], 'activation_function':found[1], 'resnet_dt':timesteps == {True}}


def layer(l, act, resnet, where):
    dt = l.get('timestep')
    return {'@class':'Layer', '@version':2, 'bias':True, 'use_timestep':dt is not None,
            'activation_function':act, 'resnet':resnet, 'precision':'float64', 'trainable':True,
            '@variables':{'w':ndarray(nested(l['weights'], where)), 'b':ndarray(nested(l['bias'], where)),
                          'idt':None if dt is None else ndarray(nested(dt, where))}}


def network(net, arch, ni, fitting, where):
    act, hidden = arch['activation_function'], len(arch['neuron'])
    layers = [layer(l, act if i < hidden else 'none', i < hidden, f'{where} layer {i}') for i, l in enumerate(net['layers'])]
    out = {'@class':'FittingNetwork' if fitting else 'EmbeddingNetwork', '@version':1 if fitting else 2,
           'in_dim':ni, **arch, 'neuron':list(arch['neuron']), 'precision':'float64', 'layers':layers}
    return {**out, 'out_dim':1, 'bias_out':True} if fitting else {**out, 'bias':True}


def cleared(net):
    """The same network with every parameter zero."""
    def zero(value): return [zero(v) for v in value] if isinstance(value, list) else 0.0
    return {**net, 'layers':[{**l, '@variables':{k:None if v is None else ndarray(zero(v['value']))
                                                 for k,v in l['@variables'].items()}} for l in net['layers']]}


def collection(nets, ndim, nt, kind):
    return {'@class':'NetworkCollection', '@version':1, 'ndim':ndim, 'ntypes':nt, 'network_type':kind+'_network', 'networks':nets}


def descriptor(d, types, where):
    """One native se_e2_a, se_e2_r or se_e3 descriptor: DeepMD's serialized one, its
    section of an input script, and the number of its components."""
    nt = len(types)
    need(isinstance(d, dict) and d.get('kind') in ('se_e2_a', 'se_e2_r', 'se_e3'),
         f'{where}: only se_e2_a, se_e2_r, se_e3, hybrids of them and dpa1 on its own are supported (no hybrid or dpa1 in a hybrid)')
    fields(d, 'kind rcut rcut_smth sel normalization embedding', where, ('axis_neuron', 'type_one_side', 'list'))
    kind, table, sel, axis = d['kind'], d['embedding'], d['sel'], d.get('axis_neuron', 0)
    one_side = d.get('type_one_side', False)
    need(type(one_side) is bool, f'{where}.type_one_side: expected boolean')
    need(not d.get('list'), f'{where}: only a hybrid has a list of descriptors')
    need(isinstance(table, list) and len(table) == nt and all(isinstance(row, list) and len(row) == nt for row in table),
         f'{where}.embedding: expected a network per pair of types')
    need(isinstance(sel, list) and len(sel) == nt and all(type(n) is int and n >= 0 for n in sel) and 0 < sum(sel) <= 65536,
         f'{where}.sel: expected a capacity per type')
    need(kind == 'se_e2_a' or all(sel),
         f'{where}.sel: no capacity for {", ".join(t for t, n in zip(types, sel) if not n)} is unsupported in {kind}: '
         'DeepMD-kit 3.1.3 divides by the capacity of every type there (NaN); train with 1 or more')
    need(isinstance(d['normalization'], list) and len(d['normalization']) == nt, f'{where}.normalization: expected an entry per type')
    need(kind != 'se_e2_r' or one_side,
         f'{where}: se_e2_r with a net per pair of types is unsupported: DeepMD-kit 3.1.3 has one per neighbor type (type_one_side)')
    need(kind != 'se_e3' or not one_side, f'{where}: type_one_side does not apply to se_e3')
    need(not one_side or all(row == table[0] for row in table),
         f'{where}: type_one_side, but the networks of a neighbor type differ between central types')
    need(kind != 'se_e3' or all(table[i][j] == table[j][i] for i in range(nt) for j in range(i)),
         f'{where}: the se_e3 network of a pair of neighbor types must be the same in either order')
    arch = architecture([(f'.embedding[{i}][{j}]', table[i][j]) for i in range(nt) for j in range(nt)], False, where)
    # DeepMD's flat index has the first type of a pair as the least significant digit.
    pairs = [(0, j) for j in range(nt)] if one_side else [(i, j) for j in range(nt) for i in range(nt)]
    nets = [network(table[i][j], arch, 1, False, f'{where}.embedding[{i}][{j}]') for i, j in pairs]
    if kind == 'se_e3':
        # DeepMD-kit evaluates the net of the neighbor types t <= u only; its reference
        # backend writes the others as zeros, and so does this.
        nets = [net if i <= j else cleared(net) for net, (i, j) in zip(nets, pairs)]
    components = 1 if kind == 'se_e2_r' else 4
    davg, dstd = [], []
    for i, norm in enumerate(d['normalization']):
        spot = f'{where}.normalization[{i}]'
        fields(norm, 'mean std', spot)
        for rows, key in ((davg, 'mean'), (dstd, 'std')):
            values = nested(norm[key], spot)
            need(isinstance(values, list) and len(values) == 4, f'{spot}: expected four entries')
            if kind == 'se_e3' and key == 'std' and values[0] == 1.0:
                # The native model has no radial width here and DeepMD-kit does not evaluate it,
                # but takes the length of its compression tables from it: with a radial width
                # above that of the directions it reads past their end (NaN, 3.1.3).
                values = [values[1], *values[1:]]
            rows.append([values[:components] for _ in range(sum(sel))])
    rc, rs = nested([d['rcut'], d['rcut_smth']], f'{where}: radii')
    common = {'rcut':rc, 'rcut_smth':rs, 'sel':list(sel), **arch, 'exclude_types':[], 'env_protection':0.0,
              'set_davg_zero':False, 'precision':'float64', 'trainable':True}
    if kind == 'se_e2_a': common['axis_neuron'] = axis
    else: need(axis == 0, f'{where}: {kind} has no axis neurons')
    if kind != 'se_e3': common['type_one_side'] = one_side
    serialized = {'@class':'Descriptor', '@version':2, 'type':KINDS[kind][1], **common,
                  'embeddings':collection(nets, 1 if one_side else 2, nt, 'embedding'),
                  'env_mat':{'rcut':rc, 'rcut_smth':rs, 'protection':0.0, 'use_exp_switch':False},
                  '@variables':{'davg':ndarray(davg), 'dstd':ndarray(dstd)}, 'type_map':list(types)}
    if kind != 'se_e3': serialized['spin'] = None
    return serialized, {'type':KINDS[kind][2], **common}, arch['neuron'][-1] * (axis if kind == 'se_e2_a' else 1)


def dpa1(d, types):
    """The native dpa1 descriptor: DeepMD's serialized one, its section of an input
    script, and the number of inputs of the fitting net."""
    where, nt = 'descriptor', len(types)
    fields(d, 'kind attn_layer tebd_input_mode rcut rcut_smth sel axis_neuron normalization type_one_side '
              'concat_output_tebd use_tebd_bias type_embedding embedding', where)
    need(type(d['attn_layer']) is int and d['attn_layer'] == 0 and d['tebd_input_mode'] == 'concat',
         f'{where}: only attn_layer 0 with tebd_input_mode "concat" is supported')
    for k in ('type_one_side', 'concat_output_tebd', 'use_tebd_bias'):
        need(type(d[k]) is bool, f'{where}.{k}: expected boolean')
    sel, axis = d['sel'], d['axis_neuron']
    need(isinstance(sel, list) and len(sel) == 1 and type(sel[0]) is int and 0 < sel[0] <= 65536,
         f'{where}.sel: expected one capacity for neighbors of any type')
    need(type(axis) is int, f'{where}.axis_neuron: expected an integer')
    need(isinstance(d['normalization'], list) and len(d['normalization']) == nt, f'{where}.normalization: expected an entry per type')
    of_types = architecture([('.type_embedding', d['type_embedding'])], False, where)
    need(len(of_types['neuron']) == 1 and of_types['activation_function'] == 'linear' and not of_types['resnet_dt'],
         f'{where}.type_embedding: DeepMD-kit has one linear layer there, without a timestep')
    tebd, biased = of_types['neuron'][0], d['use_tebd_bias']
    of_types['activation_function'] = 'Linear'  # DeepMD-kit's spelling here
    embedded = {**network(d['type_embedding'], of_types, nt, False, f'{where}.type_embedding'), 'bias':biased}
    if not biased:
        # Whether the bias that is left out was zero, reading the result back tells.
        for l in embedded['layers']:
            l['bias'] = False
            l['@variables']['b'] = None
    arch = architecture([('.embedding', d['embedding'])], False, where)
    net = network(d['embedding'], arch, 1 + tebd*(1 if d['type_one_side'] else 2), False, f'{where}.embedding')
    davg, dstd = [], []
    for i, norm in enumerate(d['normalization']):
        spot = f'{where}.normalization[{i}]'
        fields(norm, 'mean std', spot)
        for rows, key in ((davg, 'mean'), (dstd, 'std')):
            values = nested(norm[key], spot)
            need(isinstance(values, list) and len(values) == 4, f'{spot}: expected four entries')
            rows.append([values for _ in range(sel[0])])
    rc, rs = nested([d['rcut'], d['rcut_smth']], f'{where}: radii')
    # Without attention layers these options have no effect. They are the defaults of
    # DeepMD-kit's input files; the TensorFlow backend reads no other smooth_type_embedding.
    of_attention = {'scaling_factor':1.0, 'normalize':True, 'trainable_ln':True, 'ln_eps':1e-5}
    common = {'rcut':rc, 'rcut_smth':rs, **arch, 'axis_neuron':axis, 'tebd_dim':tebd, 'tebd_input_mode':'concat',
              'set_davg_zero':True, 'attn':128, 'attn_layer':0, 'attn_dotr':True, 'attn_mask':False, **of_attention,
              'smooth_type_embedding':False, 'type_one_side':d['type_one_side'], 'concat_output_tebd':d['concat_output_tebd'],
              'use_econf_tebd':False, 'use_tebd_bias':biased, 'precision':'float64', 'exclude_types':[],
              'env_protection':0.0, 'trainable':True}
    serialized = {'@class':'Descriptor', '@version':2, 'type':'dpa1', **common, 'sel':list(sel), 'ntypes':nt,
                  'temperature':None, 'spin':None, 'type_map':list(types), 'embeddings':collection([net], 0, nt, 'embedding'),
                  'attention_layers':{'@class':'NeighborGatedAttention', '@version':1, 'layer_num':0, 'nnei':sel[0],
                                      'embed_dim':arch['neuron'][-1], 'hidden_dim':128, 'dotr':True, 'do_mask':False,
                                      **of_attention, 'temperature':None, 'precision':'float64', 'attention_layers':[]},
                  'type_embedding':{'@class':'TypeEmbedNet', '@version':2, 'ntypes':nt, **of_types, 'precision':'float64',
                                    'trainable':True, 'padding':True, 'use_econf_tebd':False, 'use_tebd_bias':biased,
                                    'type_map':list(types), 'embedding':embedded},
                  'env_mat':{'rcut':rc, 'rcut_smth':rs, 'protection':0.0, 'use_exp_switch':False},
                  '@variables':{'davg':ndarray(davg), 'dstd':ndarray(dstd)}}
    return serialized, {'type':'dpa1', **common, 'sel':sel[0]}, arch['neuron'][-1]*axis + (tebd if d['concat_output_tebd'] else 0)


def canonical(model):
    """A native model with every optional field written out, for a comparison."""
    def network(net): return {'layers':[{'timestep':None, **l} for l in net['layers']]}
    if model['descriptor']['kind'] == 'dpa1':
        d = model['descriptor']
        return {**model, 'descriptor':{**d, **{k:network(d[k]) for k in ('type_embedding', 'embedding')}},
                'fitting':network(model['fitting'])}
    def part(d):
        return {'axis_neuron':0, 'type_one_side':False, **d, 'normalization':d.get('normalization', []),
                'embedding':[[network(n) for n in row] for row in d.get('embedding', [])],
                'list':[part(p) for p in d.get('list', [])]}
    return {**model, 'descriptor':part(model['descriptor']), 'fitting':[network(n) for n in model['fitting']]}


def difference(a, b, where='model'):
    """The place of the first difference between two trees, or None."""
    if isinstance(a, dict) and isinstance(b, dict) and a.keys() == b.keys():
        pairs = [(a[k], b[k], f'{where}.{k}') for k in a]
    elif isinstance(a, list) and isinstance(b, list) and len(a) == len(b):
        pairs = [(x, y, f'{where}[{i}]') for i, (x, y) in enumerate(zip(a, b))]
    else:
        return None if a == b else where
    return next((found for found in (difference(*pair) for pair in pairs) if found), None)


def export(native, min_nbor_dist=None):
    """The tree of a DeepMD-kit 3.1.3 .dp/.yaml file, as `convert_deepmd.load_data` returns it."""
    fields(native, 'format version precision units type_map descriptor fitting atom_energy_bias', 'model')
    need(type(native['version']) is int and native['version'] == 1, 'only version 1 of the native format is supported')
    need(native['precision'] == 'float64', 'only float64 native models are supported')
    need(native['units'] == 'EvAngstrom', 'only EvAngstrom models are supported: DeepMD-kit potentials are in eV and angstrom')
    types, d = native['type_map'], native['descriptor']
    need(isinstance(types, list) and types and all(isinstance(t, str) for t in types), 'type_map: expected chemical symbols')
    nt = len(types)
    need(isinstance(d, dict) and d.get('kind') in KINDS and native['format'] == KINDS[d['kind']][0],
         f'unsupported native format {native["format"]!r} with this descriptor')
    if d['kind'] == 'hybrid':
        fields(d, 'kind rcut rcut_smth sel list', 'descriptor', ('axis_neuron', 'type_one_side', 'normalization', 'embedding'))
        need(isinstance(d['list'], list) and 0 < len(d['list']) <= 16, 'descriptor.list: expected 1 to 16 descriptors')
        parts = [descriptor(part, types, f'descriptor.list[{i}]') for i, part in enumerate(d['list'])]
        serialized = {'@class':'Descriptor', '@version':1, 'type':'hybrid', 'list':[p[0] for p in parts]}
        script, features = {'type':'hybrid', 'list':[p[1] for p in parts]}, sum(p[2] for p in parts)
    elif d['kind'] == 'dpa1':
        serialized, script, features = dpa1(d, types)
    else:
        serialized, script, features = descriptor(d, types, 'descriptor')
    fitting, bias, mixed = native['fitting'], native['atom_energy_bias'], d['kind'] == 'dpa1'
    if mixed: fitting = [fitting]  # one net for all types
    need(isinstance(fitting, list) and len(fitting) == (1 if mixed else nt), 'fitting: expected a network per type')
    need(isinstance(bias, list) and len(bias) == nt, 'atom_energy_bias: expected an entry per type')
    arch = architecture([(f'[{i}]', net) for i, net in enumerate(fitting)], True, 'fitting')
    nets = [network(net, arch, features, True, f'fitting[{i}]') for i, net in enumerate(fitting)]
    # The bias goes where DeepMD-kit's PyTorch trainer keeps it: `out_bias` of the model,
    # with zeros in the fitting. It is added once.
    model = {'@class':'Model', '@version':2, 'type':'standard', 'type_map':list(types),
             'atom_exclude_types':[], 'pair_exclude_types':[], 'rcond':None, 'preset_out_bias':None,
             '@variables':{'out_bias':ndarray([[[b] for b in nested(bias, 'atom_energy_bias')]]),
                           'out_std':ndarray([[[1.0] for _ in types]])},
             'descriptor':serialized,
             'fitting':{'@class':'Fitting', '@version':4, 'type':'ener', 'var_name':'energy', 'dim_out':1,
                        'ntypes':nt, 'dim_descrpt':features, **arch, 'precision':'float64', 'numb_fparam':0,
                        'numb_aparam':0, 'dim_case_embd':0, 'default_fparam':None, 'mixed_types':mixed,
                        'exclude_types':[], 'rcond':None, 'tot_ener_zero':False, 'layer_name':None,
                        'trainable':[True]*(len(arch['neuron'])+1), 'use_aparam_as_mask':False, 'spin':None,
                        'atom_ener':None, 'type_map':list(types), 'nets':collection(nets, 0 if mixed else 1, nt, 'fitting'),
                        '@variables':{'bias_atom_e':ndarray([[0.0] for _ in types]), 'case_embd':None, 'fparam_avg':None,
                                      'fparam_inv_std':None, 'aparam_avg':None, 'aparam_inv_std':None}}}
    # From this section DeepMD-kit builds the model again when it reads a frozen one
    # (dp compress, dp convert-backend), so it must say everything the networks do.
    definition = {'type':'standard', 'type_map':list(types), 'descriptor':script,
                  'fitting_net':{'type':'ener', **arch, 'precision':'float64'},
                  'atom_exclude_types':[], 'pair_exclude_types':[]}
    variables = {}
    if min_nbor_dist is not None:
        rcut = max(part['rcut'] for part in serialized.get('list', [serialized]))
        need(math.isfinite(min_nbor_dist) and 0 < min_nbor_dist < rcut, 'min_nbor_dist must lie between zero and the cutoff')
        variables['min_nbor_dist'] = ndarray(float(min_nbor_dist))
    # `software` and `version` name the schema, which DeepMD-kit and the importer go by.
    data = {'software':'deepmd-kit', 'version':'3.1.3', 'time':str(datetime.datetime.now(tz=datetime.timezone.utc)),
            'backend':'omniMD', 'model':model, 'model_def_script':definition, '@variables':variables}
    # The importer checks every shape and number, and nothing may be lost on the way.
    lost = difference(canonical(native), canonical(convert(data, 'dpmodel')))
    need(lost is None, f'{lost}: DeepMD-kit has no counterpart of this value')
    return data


def without_tensorflow_residuals(fitting):
    """Whether DeepMD-kit's TensorFlow backend computes something else of this serialized
    fitting: its net has a residual, and the timestep in it, only from one hidden layer to
    the next of the same width (3.1.3, tf/fit/ener.py), the PyTorch net and the native one
    also from the descriptor to the first layer and where a width doubles."""
    first, widths = fitting['dim_descrpt'], fitting['neuron']
    return widths[0] in (first, 2*first) or any(b == 2*a for a, b in zip(widths, widths[1:]))


def save_data(data, path):
    """Write a new .dp or .yaml file as DeepMD-kit does; nothing is left behind if that fails."""
    path = Path(path)
    need(path.suffix in ('.dp', '.yaml', '.yml'), 'supported outputs are .dp, .yaml and .yml')
    if path.suffix != '.dp':
        import yaml
        text = yaml.safe_dump(data)
        out = path.open('x', encoding='utf-8', newline='\n')
        try:
            with out: out.write(text)
        except BaseException:
            path.unlink()
            raise
        return
    import h5py
    import numpy as np
    handle, count = h5py.File(path, 'x'), 0
    def encode(value):
        nonlocal count
        if isinstance(value, dict):
            if not value.get('@is_variable'): return {k:encode(v) for k,v in value.items()}
            name, count = f'variable_{count:04d}', count + 1
            return handle.create_dataset(name, data=np.asarray(value['value'], dtype='float64')).name
        return [encode(v) for v in value] if isinstance(value, list) else value
    try:
        with handle: handle.attrs['json'] = json.dumps(encode(data), separators=(',', ':'), allow_nan=False)
    except BaseException:
        path.unlink()
        raise


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('input', help='native JSON model')
    parser.add_argument('output', help='new .dp, .yaml or .yml file; existing files are not overwritten')
    parser.add_argument('--min-nbor-dist', type=float,
                        help='shortest distance of the training data in angstrom (omnimd-native-stat reports it): '
                             'dp compress takes its tables from it. The native model does not keep it')
    args = parser.parse_args()
    output = Path(args.output)
    try:
        need(not output.exists(), f'{output} exists already')
        source = Path(args.input).read_bytes()
        native = json.loads(source, object_pairs_hook=unique)
        data = export(native, args.min_nbor_dist)
        save_data(data, output)
        print(json.dumps({'input_sha256':hashlib.sha256(source).hexdigest(),
                          'output_sha256':hashlib.sha256(output.read_bytes()).hexdigest(),
                          'schema':'deepmd-kit 3.1.3', 'format':native['format'], 'type_map':native['type_map'],
                          'min_nbor_dist':args.min_nbor_dist}))
    except (ConversionError, ValueError, TypeError, KeyError, OSError, ImportError, RecursionError, OverflowError) as exc:
        print(f'export failed: {exc}', file=sys.stderr)
        return 1
    if without_tensorflow_residuals(data['model']['fitting']):
        print('warning: the TensorFlow backend of DeepMD-kit 3.1.3 leaves out residuals of these fitting nets without a word: '
              'do not convert this model to .pb', file=sys.stderr)
    script = data['model_def_script']['descriptor']
    if script['type'] == 'dpa1':
        print('note: dp compress 3.1.3 takes no dpa1 model with tebd_input_mode "concat", and the .pb has been '
              'checked for a few small models only, not all of them right: use the frozen .pth', file=sys.stderr)
    elif any(part['resnet_dt'] for part in script.get('list', [script])):
        print('warning: the embedding nets have timesteps (resnet_dt), which dp --pt compress 3.1.3 leaves out without a word: '
              'do not compress this model', file=sys.stderr)
    elif args.min_nbor_dist is None:
        print('note: no --min-nbor-dist, so dp compress needs the training data (dp --pt compress -t input.json)', file=sys.stderr)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
