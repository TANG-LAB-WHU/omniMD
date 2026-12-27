"""Strict DeepMD-kit 3.1.3 .dp/.yaml -> omnimd-native-se-e2-a v1 or, for an
se_e2_r (se_r) descriptor, omnimd-native-se-e2-r v1, or, for an se_e3
descriptor, omnimd-native-se-e3 v1, or, for a hybrid of such descriptors,
omnimd-native-hybrid v1, or, for DPA-1 (dpa1) without attention layers,
omnimd-native-dpa1 v1.

Reads data only. Does not import DeepMD/TensorFlow, load pickle/checkpoints,
execute model graphs, infer missing architecture, or install dependencies.
.dp requires h5py; .yaml/.yml requires PyYAML's SafeLoader.
"""
import argparse
import hashlib
import json
import math
import re
import sys
import struct
from pathlib import Path


class ConversionError(ValueError):
    pass


def need(condition, message):
    if not condition:
        raise ConversionError(message)


def fields(obj, names, where, optional=()):
    need(isinstance(obj, dict), f'{where}: expected object')
    required, allowed = set(names.split()), set(names.split()) | set(optional)
    need(not (set(obj) - allowed), f'{where}: unsupported fields {sorted(set(obj)-allowed)}')
    need(not (required - set(obj)), f'{where}: missing fields {sorted(required-set(obj))}')
    return obj


def schema(obj, name, version, names, where, optional=()):
    fields(obj, '@class @version ' + names, where, optional)
    need(obj['@class'] == name and type(obj['@version']) is int and obj['@version'] == version,
         f'{where}: expected {name} serialization version {version}')


def boolean(value, where):
    need(type(value) is bool, f'{where}: expected boolean')
    return value


def number(value, where):
    need(type(value) in (int, float) and math.isfinite(value), f'{where}: expected finite number')
    return value


def integer(value, where, minimum=0):
    need(type(value) is int and value >= minimum, f'{where}: expected integer >= {minimum}')
    return value


def unique(pairs):
    obj = {}
    for key, value in pairs:
        need(key not in obj, f'duplicate key {key!r}')
        obj[key] = value
    return obj


def array(obj, shape, where):
    fields(obj, '@class @is_variable @version dtype value', where)
    need(obj['@class'] == 'np.ndarray' and obj['@is_variable'] is True
         and type(obj['@version']) is int and obj['@version'] == 1 and obj['dtype'] == 'float64',
         f'{where}: expected typed float64 ndarray v1')
    def check(value, dims):
        if not dims:
            return float(number(value, where))
        need(isinstance(value, list) and len(value) == dims[0], f'{where}: expected shape {shape}')
        return [check(v, dims[1:]) for v in value]
    return check(obj['value'], shape)


def shortest_distance(data):
    """The shortest distance of the training data (`min_nbor_dist`), if the file states it.
    The native model has no field for it; DeepMD-kit takes its compression tables from it.
    A .dp file has it as an array; in .yaml the PyTorch backend writes a plain number."""
    value = fields(data.get('@variables', {}), '', 'envelope.variables', ('min_nbor_dist',)).get('min_nbor_dist')
    if value is None: return None
    return array(value, [], 'min_nbor_dist') if isinstance(value, dict) else number(value, 'min_nbor_dist')


def load_data(path):
    path = Path(path)
    need(path.stat().st_size <= 256 * 1024 * 1024, 'input exceeds 256 MiB limit')
    if path.suffix == '.dp':
        import h5py
        with h5py.File(path, 'r') as handle:
            data = json.loads(handle.attrs['json'], object_pairs_hook=unique)
            def decode(value, variable=False):
                if isinstance(value, dict):
                    return {k:decode(v, variable or k == '@variables') for k,v in value.items()}
                if isinstance(value, list): return [decode(v, variable) for v in value]
                if value is None or not variable: return value
                need(isinstance(value, str) and re.fullmatch(r'/variable_[0-9]+', value),
                     'HDF5 variable must be an internal root dataset reference')
                need(isinstance(handle.get(value, getlink=True), h5py.HardLink),
                     f'{value}: external and soft links are unsupported')
                ds = handle[value]
                need(isinstance(ds, h5py.Dataset) and not ds.is_virtual and not ds.external
                     and ds.compression is None and ds.dtype.kind == 'f' and ds.dtype.itemsize == 8,
                     f'{value}: expected ordinary, uncompressed float64 dataset')
                need(ds.size <= 8_000_000, f'{value}: dataset exceeds 8000000 values')
                return {'@class':'np.ndarray', '@is_variable':True, '@version':1,
                        'dtype':'float64', 'value':ds[()].tolist()}
            return decode(data)
    if path.suffix in ('.yaml', '.yml'):
        import yaml
        class UniqueSafeLoader(yaml.SafeLoader):
            pass
        def mapping(loader, node):
            return unique((loader.construct_object(k, deep=True), loader.construct_object(v, deep=True))
                          for k,v in node.value)
        UniqueSafeLoader.add_constructor(yaml.resolver.BaseResolver.DEFAULT_MAPPING_TAG, mapping)
        return yaml.load(path.read_text(encoding='utf-8'), Loader=UniqueSafeLoader)
    raise ConversionError('supported inputs are DeepMD 3.1.3 .dp, .yaml, or .yml; no .pb/.pth/pickle')


def precision(obj, where):
    # "default" is DeepMD's global precision: float64 unless the model was built
    # with DP_INTERFACE_PREC=low. Every stored array is separately required to
    # be float64 (see `array` and `load_data`), so a float32 model still fails.
    need(obj['precision'] in ('float64', 'default'),
         f'{where}: only float64 precision (explicit or default) is supported')


def activation(value, where):
    # The type embedding of DPA-1 says 'Linear'; DeepMD does not look at the case.
    supported = {'none':'linear', 'linear':'linear', 'Linear':'linear', 'tanh':'tanh', 'sigmoid':'sigmoid', 'softplus':'softplus'}
    need(value in supported, f'{where}: unsupported activation {value!r}')
    return supported[value]


def layer(obj, ni, no, where):
    schema(obj, 'Layer', 2, 'bias use_timestep activation_function resnet precision trainable @variables', where)
    precision(obj, where)
    for key in ('bias','use_timestep','resnet','trainable'): boolean(obj[key], f'{where}.{key}')
    variables = fields(obj['@variables'], 'w b idt', f'{where}.variables')
    w = array(variables['w'], [ni,no], f'{where}.w')
    if obj['bias']:
        b = array(variables['b'], [no], f'{where}.b')
    else:
        need(variables['b'] is None, f'{where}: bias=false requires null b')
        b = [0.0] * no
    if obj['use_timestep']:
        dt = array(variables['idt'], [no], f'{where}.idt')
    else:
        need(variables['idt'] is None, f'{where}: use_timestep=false requires null idt')
        dt = None
    skip = 'none'
    if obj['resnet']:
        if ni == no: skip = 'identity'
        elif 2 * ni == no: skip = 'concat2'
        # In DeepMD resnet=true on incompatible widths is an ordinary layer.
    return {'weights':w, 'bias':b, 'activation':activation(obj['activation_function'],where),
            'residual':skip, 'timestep':dt}


def network(obj, kind, ni, hidden, act, where):
    fitting = kind == 'fitting'
    keys = 'in_dim neuron activation_function resnet_dt precision layers '
    keys += 'out_dim bias_out' if fitting else 'bias'
    schema(obj, 'FittingNetwork' if fitting else 'EmbeddingNetwork', 1 if fitting else 2, keys, where)
    precision(obj, where)
    need(obj['in_dim'] == ni and obj['neuron'] == hidden, f'{where}: conflicting network dimensions')
    need(obj['activation_function'] == act, f'{where}: conflicting activation metadata')
    boolean(obj['resnet_dt'], f'{where}.resnet_dt')
    boolean(obj['bias_out' if fitting else 'bias'], f'{where}.bias')
    if fitting: need(obj['out_dim'] == 1, f'{where}: fitting output must be scalar')
    widths = [ni, *hidden, *([1] if fitting else [])]
    need(isinstance(obj['layers'],list) and len(obj['layers']) == len(widths)-1,
         f'{where}: incorrect layer count')
    layers = [layer(v, widths[i], widths[i+1], f'{where}.layer[{i}]') for i,v in enumerate(obj['layers'])]
    for i,l in enumerate(layers):
        need(l['activation'] == ('linear' if fitting and i == len(layers)-1 else activation(act,where)),
             f'{where}: layer activation conflicts with network metadata')
    if fitting:
        need(layers[-1]['residual'] == 'none' and layers[-1]['timestep'] is None,
             f'{where}: final fitting layer cannot have residual or timestep')
    return {'layers':layers}


def collection(obj, ndim, nt, kind, ni, hidden, act, where):
    schema(obj,'NetworkCollection',1,'ndim ntypes network_type networks',where)
    need(obj['ndim'] == ndim and obj['ntypes'] == nt and obj['network_type'] == kind+'_network',
         f'{where}: incorrect collection layout')
    need(isinstance(obj['networks'],list) and len(obj['networks']) == nt**ndim,
         f'{where}: network count mismatch')
    return [network(v,kind,ni,hidden,act,f'{where}[{i}]') for i,v in enumerate(obj['networks'])]


def widths(value, where):
    need(isinstance(value,list) and 0 < len(value) <= 127, f'{where}: invalid neuron list')
    for x in value: integer(x,where,1); need(x <= 65536, f'{where}: width exceeds native limit')
    return value


def descriptor(d, types, geometry, where):
    """One se_e2_a, se_e2_r (se_r) or se_e3 descriptor, alone or in the list of a
    hybrid: the native descriptor and the number of its components."""
    nt = len(types)
    need(isinstance(d, dict) and d.get('type') in ('se_e2_a', 'se_r', 'se_e2_r', 'se_e3'),
         f'{where}: only se_e2_a, se_e2_r (se_r), se_e3, hybrids of them and dpa1 on its own are supported (no hybrid or dpa1 in a hybrid, no spin)')
    # se_e2_r: the radial entry of the environment only, and no axis neurons.
    radial = d['type'] in ('se_r', 'se_e2_r')
    # se_e3: the direction entries only, one net per pair of neighbor types
    # (DeePMD-kit stores neither `type_one_side` nor `spin` for it).
    three_body = d['type'] == 'se_e3'
    common = 'type rcut rcut_smth sel neuron resnet_dt trainable exclude_types env_protection set_davg_zero activation_function precision env_mat embeddings @variables type_map'
    schema(d,'Descriptor',2,common + ('' if three_body else ' type_one_side spin') + ('' if radial or three_body else ' axis_neuron'),where)
    need(not (radial or three_body) or geometry == 'dpmodel',
         f"{d['type']} is converted with --geometry dpmodel only: its radii in a frozen TensorFlow graph have not been checked")
    precision(d,where)
    need(d['type_map'] is None or d['type_map'] == types, f'{where}: type_map mismatch')
    need(d['exclude_types'] == [] and d.get('spin') is None and d['env_protection'] == 0,
         f'{where}: exclusions, spin, and environment protection are unsupported')
    for k in ('resnet_dt','trainable','set_davg_zero') + (() if three_body else ('type_one_side',)): boolean(d[k], f'{where}.{k}')
    rc, rs = number(d['rcut'],f'{where}.rcut'), number(d['rcut_smth'],f'{where}.rcut_smth')
    need(0 <= rs < rc and math.isfinite(rc*rc), f'{where}: invalid cutoff/smoothing radii')
    env = fields(d['env_mat'],'rcut rcut_smth protection use_exp_switch',f'{where}.env_mat')
    need(env == {'rcut':rc,'rcut_smth':rs,'protection':0.0,'use_exp_switch':False},
         f'{where}: unsupported or inconsistent environment matrix (including exponential switch)')
    sel = d['sel']
    need(isinstance(sel,list) and len(sel) == nt,f'{where}: sel/type_map size mismatch')
    for x in sel: integer(x,f'{where}.sel')
    slots = sum(sel)
    need(0 < slots <= 65536,f'{where}: sum(sel) outside native capacity range')
    neurons = widths(d['neuron'],f'{where}: embedding neurons')
    if radial or three_body:
        axis, features = 0, neurons[-1]
    else:
        axis = integer(d['axis_neuron'],f'{where}.axis_neuron',1)
        need(axis <= neurons[-1], f'{where}: axis_neuron exceeds embedding width')
        features = neurons[-1]*axis
    components = 1 if radial else 4
    dv = fields(d['@variables'],'davg dstd',f'{where}.variables')
    avg = array(dv['davg'],[nt,slots,components],f'{where}.davg')
    std = array(dv['dstd'],[nt,slots,components],f'{where}.dstd')
    normalization = []
    for i in range(nt):
        mean, scale = avg[i][0], std[i][0]
        need(all(row == mean for row in avg[i]) and all(row == scale for row in std[i]),
             f'{where}: type {i}: nonuniform per-slot normalization is unsupported')
        if radial:
            # The native layout keeps four entries: the others are a zero mean and a unit width.
            need(scale[0] > 0, f'{where}: type {i}: the normalization width must be positive')
            mean, scale = mean + [0.0]*3, scale + [1.0]*3
        need(mean[1:] == [0.0]*3 and all(s>0 for s in scale) and scale[1] == scale[2] == scale[3],
             f'{where}: type {i}: angular normalization must be isotropic with zero mean')
        if three_body:
            # The descriptor reads the direction entries only: DeePMD-kit keeps a radial
            # mean and width that it never uses, the native layout a zero and a one.
            mean, scale = [0.0]*4, [1.0] + scale[1:]
        normalization.append({'mean':mean,'std':scale})
    ndim = 2 if three_body else 1 if d['type_one_side'] else 2
    embeddings = collection(d['embeddings'],ndim,nt,'embedding',1,neurons,d['activation_function'],f'{where}.embedding')
    # DeepMD NetworkCollection uses the FIRST tuple component as least significant.
    if three_body:
        # The net of the neighbor types (t, u), t <= u, is at t + nt*u; the nets at the
        # other places are never evaluated (the reference backend writes them as zeros).
        # The native table has the net of a pair in either order.
        embedding = [[embeddings[min(i,j)+nt*max(i,j)] for j in range(nt)] for i in range(nt)]
    else:
        embedding = [[embeddings[j if ndim == 1 else i+nt*j] for j in range(nt)] for i in range(nt)]
    if geometry == 'tensorflow':
        # TensorFlow AttrValue.float stores environment-op radii as IEEE f32,
        # even when model weights, coordinates and environment math are f64.
        rc, rs = (struct.unpack('<f', struct.pack('<f', value))[0] for value in (rc,rs))
        need(0 <= rs < rc and math.isfinite(rc), 'TensorFlow cutoff rounding collapses/overflows radii')
    # One net per neighbor type: the native table repeats it for every central
    # type and says so, for a trainer to keep the rows alike.
    one_side = {'type_one_side':True} if ndim == 1 else {}
    kind = 'se_e3' if three_body else 'se_e2_r' if radial else 'se_e2_a'
    return ({'kind':kind,'rcut':rc,'rcut_smth':rs,'sel':sel,'axis_neuron':axis,
             'normalization':normalization,**one_side,'embedding':embedding}, features)


def dpa1(d, types, geometry, where='descriptor'):
    """DPA-1 without attention layers and with the type embeddings as inputs of the
    embedding net: the native descriptor and the number of inputs of the one fitting net."""
    nt = len(types)
    schema(d,'Descriptor',2,'type rcut rcut_smth sel ntypes neuron axis_neuron tebd_dim tebd_input_mode set_davg_zero attn attn_layer attn_dotr attn_mask activation_function resnet_dt scaling_factor normalize temperature trainable_ln ln_eps smooth_type_embedding type_one_side concat_output_tebd use_econf_tebd use_tebd_bias type_map precision embeddings attention_layers env_mat type_embedding exclude_types env_protection @variables trainable spin',where,('embeddings_strip',))
    need(geometry == 'dpmodel',
         'dpa1 is converted with --geometry dpmodel only: its frozen TensorFlow graphs have not been checked')
    need(d['attn_layer'] == 0 and type(d['attn_layer']) is int,
         f'{where}: attn_layer {d["attn_layer"]!r}: attention layers are unsupported, only attn_layer 0')
    need(d['tebd_input_mode'] == 'concat',
         f'{where}: tebd_input_mode {d["tebd_input_mode"]!r} is unsupported, only "concat"')
    need('embeddings_strip' not in d, f'{where}: embeddings_strip in "concat" mode')
    need(d['use_econf_tebd'] is False, f'{where}: use_econf_tebd=true is unsupported')
    need(d['attn_mask'] is False, f'{where}: attn_mask=true is unsupported')
    precision(d,where)
    need(d['type_map'] is None or d['type_map'] == types, f'{where}: type_map mismatch')
    need(d['ntypes'] == nt, f'{where}: ntypes mismatch')
    need(d['exclude_types'] == [] and d['spin'] is None and d['env_protection'] == 0,
         f'{where}: exclusions, spin, and environment protection are unsupported')
    # Without attention layers and with "concat", nothing reads the other options.
    for k in ('resnet_dt','trainable','set_davg_zero','type_one_side','concat_output_tebd','use_tebd_bias'):
        boolean(d[k], f'{where}.{k}')
    rc, rs = number(d['rcut'],f'{where}.rcut'), number(d['rcut_smth'],f'{where}.rcut_smth')
    need(0 <= rs < rc and math.isfinite(rc*rc), f'{where}: invalid cutoff/smoothing radii')
    env = fields(d['env_mat'],'rcut rcut_smth protection use_exp_switch',f'{where}.env_mat')
    need(env == {'rcut':rc,'rcut_smth':rs,'protection':0.0,'use_exp_switch':False},
         f'{where}: unsupported or inconsistent environment matrix (including exponential switch)')
    # One list of the nearest neighbors of any type: only the sum of `sel` counts.
    need(isinstance(d['sel'],list) and d['sel'],f'{where}: sel must be a list')
    slots = sum(integer(x,f'{where}.sel') for x in d['sel'])
    need(0 < slots <= 65536,f'{where}: sum(sel) outside native capacity range')
    neurons = widths(d['neuron'],f'{where}: embedding neurons')
    axis = integer(d['axis_neuron'],f'{where}.axis_neuron',1)
    need(axis <= neurons[-1], f'{where}: axis_neuron exceeds embedding width')
    dv = fields(d['@variables'],'davg dstd',f'{where}.variables')
    # The flag set_davg_zero is no proof: the stored means are what DeePMD-kit uses.
    need(array(dv['davg'],[nt,slots,4],f'{where}.davg') == [[[0.0]*4]*slots]*nt,
         f'{where}: a mean of the environment other than zero is unsupported (set_davg_zero): the empty slots would have a type')
    std = array(dv['dstd'],[nt,slots,4],f'{where}.dstd')
    for i, rows in enumerate(std):
        need(all(row == rows[0] for row in rows),
             f'{where}: type {i}: nonuniform per-slot normalization is unsupported')
        need(all(s>0 for s in rows[0]) and rows[0][1] == rows[0][2] == rows[0][3],
             f'{where}: type {i}: angular normalization must be isotropic')
    a = d['attention_layers']
    schema(a,'NeighborGatedAttention',1,'layer_num nnei embed_dim hidden_dim dotr do_mask scaling_factor normalize temperature trainable_ln ln_eps precision attention_layers',f'{where}.attention_layers')
    need(a['layer_num'] == 0 and a['attention_layers'] == [], f'{where}: attention layers are unsupported')
    tebd = integer(d['tebd_dim'],f'{where}.tebd_dim',1)
    t = d['type_embedding']
    schema(t,'TypeEmbedNet',2,'ntypes neuron resnet_dt precision activation_function trainable padding use_econf_tebd use_tebd_bias type_map embedding',f'{where}.type_embedding')
    precision(t,f'{where}.type_embedding')
    need(t['ntypes'] == nt and t['neuron'] == [tebd] and t['use_econf_tebd'] is False
         and t['use_tebd_bias'] is d['use_tebd_bias'] and (t['type_map'] is None or t['type_map'] == types)
         and activation(t['activation_function'],f'{where}.type_embedding') == 'linear',
         f'{where}.type_embedding: conflicts with the descriptor')
    types_net = network(t['embedding'],'embedding',nt,[tebd],t['activation_function'],f'{where}.type_embedding')
    need(t['embedding']['bias'] is d['use_tebd_bias'] and t['embedding']['layers'][0]['bias'] is d['use_tebd_bias']
         and types_net['layers'][0]['timestep'] is None, f'{where}.type_embedding: conflicts with use_tebd_bias, or has a timestep')
    # Inputs: the radial entry, the neighbor's type and, two-sided, the central type.
    embedding, = collection(d['embeddings'],0,nt,'embedding',1+tebd*(1 if d['type_one_side'] else 2),neurons,d['activation_function'],f'{where}.embedding')
    return ({'kind':'dpa1','attn_layer':0,'tebd_input_mode':'concat','rcut':rc,'rcut_smth':rs,'sel':[slots],
             'axis_neuron':axis,'normalization':[{'mean':[0.0]*4,'std':rows[0]} for rows in std],
             'type_one_side':d['type_one_side'],'concat_output_tebd':d['concat_output_tebd'],
             'use_tebd_bias':d['use_tebd_bias'],'type_embedding':types_net,'embedding':embedding},
            neurons[-1]*axis + (tebd if d['concat_output_tebd'] else 0))


def hybrid(d, types, geometry):
    """A hybrid: the descriptors of its list, each with cutoffs, slots, normalization
    and nets of its own. DeePMD-kit makes one neighbor list for all of them, with the
    largest cutoff and of every type the most slots, and gives each descriptor the
    nearest `sel[t]` of the list's neighbors of type t; the native model says what
    that list is. Returns the native descriptor and the number of its components."""
    schema(d,'Descriptor',1,'type list','descriptor')
    need(geometry == 'dpmodel',
         'a hybrid is converted with --geometry dpmodel only: how a frozen TensorFlow graph selects the neighbors of its descriptors has not been checked')
    members = d['list']
    need(isinstance(members,list) and 0 < len(members) <= 16, 'descriptor.list: expected 1 to 16 descriptors')
    parts, features = [], 0
    for i, member in enumerate(members):
        native, count = descriptor(member, types, geometry, f'descriptor.list[{i}]')
        parts.append(native)
        features += count
    sel = [max(part['sel'][t] for part in parts) for t in range(len(types))]
    need(sum(sel) <= 65536, 'descriptor: sum(sel) of the shared neighbor list outside native capacity range')
    return ({'kind':'hybrid','rcut':max(part['rcut'] for part in parts),
             'rcut_smth':min(part['rcut_smth'] for part in parts),'sel':sel,'list':parts}, features)


def convert(data, geometry):
    need(geometry in ("dpmodel", "tensorflow"), "geometry must explicitly select dpmodel or tensorflow")
    fields(data, 'software version time model', 'envelope',
           ('model_def_script','backend','tf_version','pt_version','@variables'))
    need(data['software'] == 'deepmd-kit' and data['version'] == '3.1.3',
         'only producer deepmd-kit 3.1.3 is supported')
    shortest_distance(data)
    m = data['model']
    schema(m,'Model',2,'type type_map atom_exclude_types pair_exclude_types rcond preset_out_bias @variables descriptor fitting','model')
    need(m['type'] == 'standard', 'only the standard model is supported')
    need(m['atom_exclude_types'] == [] and m['pair_exclude_types'] == [], 'model exclusions are unsupported')
    types = m['type_map']
    elements = 'H He Li Be B C N O F Ne Na Mg Al Si P S Cl Ar K Ca Sc Ti V Cr Mn Fe Co Ni Cu Zn Ga Ge As Se Br Kr Rb Sr Y Zr Nb Mo Tc Ru Rh Pd Ag Cd In Sn Sb Te I Xe Cs Ba La Ce Pr Nd Pm Sm Eu Gd Tb Dy Ho Er Tm Yb Lu Hf Ta W Re Os Ir Pt Au Hg Tl Pb Bi Po At Rn Fr Ra Ac Th Pa U Np Pu Am Cm Bk Cf Es Fm Md No Lr Rf Db Sg Bh Hs Mt Ds Rg Cn Nh Fl Mc Lv Ts Og'.split()
    need(isinstance(types,list) and 0 < len(types) <= 256 and all(t in elements for t in types)
         and len(set(types)) == len(types), 'invalid ordered chemical type_map')
    nt = len(types)
    mv = fields(m['@variables'],'out_bias out_std','model.variables')
    offset = array(mv['out_bias'],[1,nt,1],'out_bias')[0]
    need(array(mv['out_std'],[1,nt,1],'out_std') == [[[1.0] for _ in types]],
         'non-unit out_std is unsupported (DeepMD backends differ in its semantics)')
    d = m['descriptor']
    need(isinstance(d, dict), 'descriptor: expected object')
    if d.get('type') == 'hybrid':
        native, features = hybrid(d, types, geometry)
    elif d.get('type') == 'dpa1':
        native, features = dpa1(d, types, geometry)
    else:
        native, features = descriptor(d, types, geometry, 'descriptor')
    f = m['fitting']
    schema(f,'Fitting',4,'type var_name ntypes dim_descrpt neuron resnet_dt numb_fparam numb_aparam dim_case_embd default_fparam rcond activation_function precision mixed_types exclude_types @variables type_map tot_ener_zero trainable layer_name use_aparam_as_mask spin dim_out atom_ener nets','fitting')
    precision(f,'fitting')
    need(f['type'] == 'ener' and f['var_name'] == 'energy' and f['dim_out'] == 1 and f['ntypes'] == nt,
         'only scalar energy fitting with matching ntypes is supported')
    need(f['dim_descrpt'] == features, 'fitting descriptor size mismatch')
    need(f['type_map'] is None or f['type_map'] == types,'fitting type_map mismatch')
    for k in ('numb_fparam','numb_aparam','dim_case_embd'):
        need(type(f[k]) is int and f[k] == 0, f'{k} is unsupported')
    for k in ('tot_ener_zero','use_aparam_as_mask'):
        need(f[k] is False, f'{k}=true is unsupported')
    # One fitting net for all types goes with a descriptor that has the types in it.
    mixed = native['kind'] == 'dpa1'
    need(f['mixed_types'] is mixed, f'mixed_types={f["mixed_types"]!r} is unsupported with a {native["kind"]} descriptor')
    need(f['default_fparam'] is None and f['spin'] is None and f['exclude_types'] == [],
         'fitting defaults/spin/exclusions are unsupported')
    need(f['atom_ener'] is None or f['atom_ener'] == [] or f['atom_ener'] == [None]*nt, 'atom_ener vacuum subtraction is unsupported')
    fv = fields(f['@variables'],'bias_atom_e case_embd fparam_avg fparam_inv_std aparam_avg aparam_inv_std','fitting.variables')
    for k,v in fv.items():
        if k != 'bias_atom_e': need(v is None, f'{k} must be null')
    bias = array(fv['bias_atom_e'],[nt,1],'bias_atom_e')
    fitting = collection(f['nets'],0 if mixed else 1,nt,'fitting',features,widths(f['neuron'],'fitting neurons'),f['activation_function'],'fitting networks')
    result = {'format':'omnimd-native-' + native['kind'].replace('_','-'),
              'version':1,'precision':'float64','units':'EvAngstrom',
              'type_map':types,'descriptor':native,
              'fitting':fitting[0] if mixed else fitting,'atom_energy_bias':[bias[i][0]+offset[i][0] for i in range(nt)]}
    # Validate the entire result is JSON-finite before exposing any output file.
    json.dumps(result,allow_nan=False)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('input')
    parser.add_argument('output', help='new native JSON file; existing files are not overwritten')
    parser.add_argument('--units', required=True, choices=['EvAngstrom'],
                        help='explicit attestation of the source training units; DeepMD does not store reliable units')
    parser.add_argument('--geometry', required=True, choices=['dpmodel','tensorflow'],
                        help='dpmodel preserves saved radii; tensorflow matches the f32 op attributes used by a frozen TF model')
    args = parser.parse_args()
    try:
        data = load_data(args.input)
        result = convert(data, args.geometry)
        encoded = json.dumps(result,indent=2,allow_nan=False)+'\n'
        with Path(args.output).open('x',encoding='utf-8',newline='\n') as out: out.write(encoded)
        print(json.dumps({'input_sha256':hashlib.sha256(Path(args.input).read_bytes()).hexdigest(),
                          'output_sha256':hashlib.sha256(encoded.encode()).hexdigest(),
                          'geometry':args.geometry,'producer':'deepmd-kit 3.1.3','format':result['format'],'type_map':result['type_map'],
                          'min_nbor_dist':shortest_distance(data)}))
    except (ConversionError, ValueError, TypeError, KeyError, OSError, ImportError, RecursionError, OverflowError) as exc:
        print(f'conversion failed: {exc}',file=sys.stderr)
        return 1
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
