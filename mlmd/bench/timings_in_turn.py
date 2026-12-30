"""omniMD, an older build of it and DeePMD-kit timed in turn on a quiet machine: the driver of the unit-8 rule.

    python timings_in_turn.py idle READINGS.json <files> --work DIR                 ten minutes of the idle desktop
    python timings_in_turn.py manifest MANIFEST.json <files> --work DIR [--between] hashes of all that is read, for the freeze
    python timings_in_turn.py trial RECORD.json <files> --manifest M --work DIR [--pairs 20]  the watcher's cost, as ratios
    python timings_in_turn.py dry RECORD.json <files> --manifest M --work DIR       a small round: valid or not, no times
    python timings_in_turn.py run RECORD.json <files> --manifest M --work DIR [--again FIRST-RECORD.json]

    <files>: --rule RULE.md --water CASES --hap CASES/hap --hap-pb MODEL.pb --new RELEASE --new-repo CHECKOUT
             --old BUILD --image sha256:... --busy-check gpu_busy.ps1 --locks DIR --p3 DIR [--toolchain DIR]
             (MODEL.pb: DeePMD-kit's frozen TensorFlow graph of the same model, the one the HAP runs use; the native model
             and the reference energies of CASES/hap were made from its .pth)

The rule (a file outside this repository, named by its hash in the manifest) is the specification; the numbers here
carry its sections. Three blocks: A, water with se_e2_a; B, water with the other descriptors; C, dynamics of a
trained HAP model. A round has the slots new build, old build, DeePMD-kit, new build again (C has no old build, but two of
DeePMD-kit, with a neighbor skin of 0 and of 2 angstrom, each with a pilot and an energy check of its own), the next round
runs backwards, and `new again` against `new` is the control. A sample is one process or one container.
Each slot begins with a sample that is thrown away. In C the time per step is what the program itself says of its steps,
without loading and the start: omniMD's engine on standard error, LAMMPS in its loop time.

The session starts only on a quiet machine (`quiet_machine.py`) and holds the lanes of the card and of the builds. Of P3
it sees only that its supervisor is gone; that P3 is over is checked by the person who starts.
While it runs it looks at the machine every 5 s, or between the samples only if the manifest was made with --between.
A look without an answer of the card's counters or of Docker takes no sample: the next answer says what became of all since
the last one, and no round is complete before it.
If the user comes back, the sample that runs ends by itself, the lanes are given back, and the round begins again once
the machine is quiet. Nothing is ever ended by force: a program that hangs is left alone, reported, and ends the
session. A file STOP in the work directory ends it too; what it says is the reason in the record.

RECORD.json is rewritten after every sample, without any time until a `run` has ended, and that of the trial, the dry run
and a `run` without a sample stays so. The work directory has the raw output and, as session.json, the times: it is not to
be opened before. A session is one process: one that ended is not taken up again, and samples of two are never mixed.
Once a `run` got as far as samples, another is refused but for one --again, which runs once more all blocks of the first
that do not count. If the driver of a session was gone without an end (a reboot, the power), --again and the report take
the session.json of its work directory: the samples of rounds that were not complete do not count.
Every start is listed in starts.txt beside the manifest, and whether it got as far as samples. Records, manifest and work
directories lie outside the checkout of the new build, which must have no changes. `timings_report.py` prints the record
of a `run`.
"""
import argparse
import datetime
import functools
import json
import math
import os
import re
import statistics
import sys
import time
import traceback
from collections import deque
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import lammps_case
import quiet_machine as quiet
from bench_alternated import errors, key, sha256

F64, F32 = 'float64', 'float32'
SIZES = (192, 1536, 12288, 98304)
# Section 3
ROUNDS = {'A': 5, 'B': 3, 'C': 5}
DYNAMICS_OMNIMD = 11000             # steps
DYNAMICS_SECONDS, DYNAMICS_UNTIMED, DYNAMICS_LEAST = 30.0, 500, 1000    # DeePMD-kit's
TIMESTEP_FS = 0.5
DRY_SIZES = (88, 169, 192, 224)     # section 9
SAMPLE_EVERY = 50                   # not in the rule: as in hap_md.py, and LAMMPS prints as often
# Section 4
OMNIMD_SECONDS = 2.0
DEEPMD_SECONDS, UNTIMED_STEPS, LEAST_STEPS, MOST_SECONDS = 5.0, 20, 50, 60.0
PILOT_EVALUATIONS, PILOT_STEPS = 3, 20      # not in the rule
PROGRAM_MASK = 0xFFFC
LIMITS = {  # eV per atom and eV/A against DeePMD-kit on the CPU, by precision and tables
    'water': {(F64, False): (1e-13, 1e-14), (F64, True): (1e-13, 5e-12), (F32, False): (5e-8, 2e-7), (F32, True): (5e-8, 2e-7)},
    'hap': {(F64, False): (1e-11, 1e-10), (F64, True): (5e-9, 2e-5), (F32, False): (1e-6, 5e-5), (F32, True): (1e-6, 5e-5)}}
DEEPMD_F32_ENERGY = 2e-6            # eV per atom, DeePMD-kit's own energies on the card; those in float64 to the digits printed
# Section 5
IDLE_S = 600.0
SESSION_S = 6 * 3600.0
PAUSES = 3                          # the third ends the session
SPOILT_IN_A_ROW = 3
HANG_S = 300.0                      # from the start of a program; none is meant to take more than two minutes
POLL_S = 0.5                        # also how often the card's clock is read, for section 6
TRIAL_PAIRS, TRIAL_MORE_PAIRS = 10, 20
TRIAL_LIMIT, TRIAL_ERROR = 0.01, 0.02   # the cost allowed, and twice its error from which on a trial decides nothing
TRIAL_SECONDS = 10.0                # a sample of 2 s would mostly fall between two looks
BETWEEN_SECONDS = 10.0
# Section 6
NEEDED = {'A': 4, 'B': 3, 'C': 4}
CONTROL, CONTROL_SMALL, SMALL_ATOMS = 0.02, 0.05, 224
HELD_KELVIN, HELD_WITHIN = 300.0, 0.01
VOID_PART = 5                       # a block is void if more than one in five does not count
# Section 7
APART = 0.05

LOOKS = {False: 'every 5 s', True: 'between the samples'}   # the manifest says which
LEFT_TABLES = 'left the embedding table range'      # as omnimd-native-gpu-eval says it
ENGINE_RATE = re.compile(r'(\d+) steps of 1 system\(s\) in [0-9.]+ s, ([0-9.]+) ms per step')   # as omnimd-mlmd says it
SAMPLED = 'got as far as samples'                   # in starts.txt
LANES = ('gpu-omnimd.1', 'build.1', 'build.2')
FOLDERS = {'se_e2_a': '.', 'se_e3': 'se-e3', 'hybrid': 'hybrid', 'hybrid_e3': 'hybrid_e3'}
MASS = lammps_case.MASS
HERE = Path(__file__).resolve().parent
OLD_RECORD = HERE / 'results' / 'omnimd-deepmd-alternated-rtx4090-2026-11-22.json'
# What decides and what reports, compared by the driver before every round and by `timings_report.py` before it prints
SCRIPTS = {path.name: path for path in [HERE / script for script in (
    'timings_in_turn.py', 'quiet_machine.py', 'lammps_case.py', 'bench_alternated.py', 'timings_report.py',
    'alternated_report.py')] + [OLD_RECORD]}


class End(Exception):
    """The session ends."""


class Pause(Exception):
    """The user goes first."""


def stamp():
    return datetime.datetime.now().isoformat(timespec='seconds')


# --- the plan (sections 3 and 4) ---------------------------------------------------------------

def grid(block, model, sizes, precisions=(F64, F32), tables=(False, True)):
    return [{'block': block, 'model': model, 'natoms': n, 'precision': p, 'tables': t}
            for n in sizes for p in precisions for t in tables]


OMNIMD = {
    'A': grid('A', 'se_e2_a', SIZES),
    'B': (grid('B', 'se_e3', (192, 1536)) + grid('B', 'se_e3', (98304,), (F32,)) + grid('B', 'hybrid', SIZES, (F32,))
          + grid('B', 'hybrid_e3', (192, 1536, 12288), (F32,))),
    'C': grid('C', 'hap', (88, 169, 224))}
DEEPMD = {
    'A': grid('A', 'se_e2_a', (192, 1536, 12288)),
    'B': (grid('B', 'hybrid', (192, 1536, 12288), (F32,)) + grid('B', 'hybrid_e3', (192, 1536), (F32,), (False,))
          + grid('B', 'se_e3', (192, 1536), (F32,), (False,)) + grid('B', 'se_e3', (192,), (F64,), (False,))),
    'C': grid('C', 'hap', (88, 169, 224), (F64,), (False,))}    # the graph that the HAP runs use
# DeePMD-kit's two rows in C, by the neighbor skin in angstrom: that of the HAP runs and LAMMPS' default, written
# into the input like the other
SKINS = {'deepmd skin 0': 0.0, 'deepmd skin 2': 2.0}
SLOTS = {'A': ('new', 'old', 'deepmd', 'new again'), 'B': ('new', 'old', 'deepmd', 'new again'),
         'C': ('new', *SKINS, 'new again')}


def is_deepmd(slot):
    """Whether a slot, or the program of one, is DeePMD-kit's."""
    return slot.startswith('deepmd')


def cases_of(slot, block, only=None):
    """The cases of a slot; `only` keeps some numbers of atoms."""
    return [c for c in (DEEPMD if is_deepmd(slot) else OMNIMD)[block] if only is None or c['natoms'] in only]


def round_plan(block, number, only=None):
    """[(slot, cases)] of a round, every second one backwards."""
    slots = [(slot, cases_of(slot, block, only)) for slot in SLOTS[block]]
    if number % 2 == 0:
        slots = [(slot, cases[::-1]) for slot, cases in reversed(slots)]
    return [(slot, cases) for slot, cases in slots if cases]


def name(case):
    return key(case['model'], case['natoms'], case['precision'], case['tables'])


def evaluations(ms, seconds=OMNIMD_SECONDS):
    return max(1, math.ceil(seconds * 1e3 / ms))


def deepmd_steps(ms, most_seconds=MOST_SECONDS):
    """As many as take 5 s, and at least 50 where those stay under a minute."""
    steps = max(1, math.ceil(DEEPMD_SECONDS * 1e3 / ms))
    return LEAST_STEPS if steps < LEAST_STEPS and LEAST_STEPS * ms < most_seconds * 1e3 else steps


def dynamics_steps(ms):
    """DeePMD-kit's timed steps in C: as many as take 30 s, at least 1,000."""
    return max(DYNAMICS_LEAST, math.ceil(DYNAMICS_SECONDS * 1e3 / ms))


# --- what counts (section 6) and what it says (section 7) --------------------------------------

def compared(now, then, beyond):
    """The change of a time, and in words. `beyond` is the larger of the limit of section 6 and twice the control; what is
    not beyond it is no change."""
    change = now / then - 1
    return {'change': change, 'said': 'no change shown' if abs(change) <= beyond else 'faster' if change < 0 else 'slower'}


def summarize(samples, blocks=tuple(SLOTS), only=None, left_tables=None):
    """Of every case: least, median, largest and number of the samples that count, whether it is measured, and the
    ratios; of DeePMD-kit's two rows in C they take the one that is faster by the least, also by the medians. `samples`
    need block, slot, case, ms and counts; `left_tables` says for a number of atoms in C whether a frame of its dynamics
    left the tables."""
    values = {}
    for s in samples:
        if s['counts']:
            values.setdefault((s['case'], s['slot']), []).append(s['ms'])
    summary = {}
    for block in blocks:
        for case in cases_of('new', block, only):
            item = summary[name(case)] = {'block': block}
            planned = [slot for slot in SLOTS[block] if case in cases_of(slot, block, only)]
            for slot in planned:
                if v := values.get((name(case), slot)):
                    item[slot] = {'least': min(v), 'median': statistics.median(v), 'largest': max(v), 'n': len(v)}
                    if block == 'C':
                        item[slot]['ns_per_day'] = TIMESTEP_FS * 1e-6 * 86400e3 / min(v)
            few = [slot for slot in planned if item.get(slot, {'n': 0})['n'] < NEEDED[block]]
            limit = CONTROL_SMALL if case['natoms'] <= SMALL_ATOMS else CONTROL
            if 'new' in item and 'new again' in item:
                item['control'] = item['new again']['least'] / item['new']['least'] - 1
            left = (left_tables or {}).get(case['natoms']) if block == 'C' and case['tables'] else False
            if few:
                item['why'] = 'too few samples: ' + ', '.join(few)
            elif abs(item['control']) > limit:
                item['why'] = f'the control is beyond {limit:.0%}'
            elif left is not False:
                item['why'] = 'a frame left the tables' if left else 'its frames were not held against the tables'
            item['measured'] = 'why' not in item
            if not item['measured']:
                continue
            item['beyond'] = max(2 * abs(item['control']), limit)
            if rows := [slot for slot in planned if is_deepmd(slot)]:
                faster = min(rows, key=lambda slot: item[slot]['least'])
                by_least, by_median = (item[faster][k] / item['new'][k] for k in ('least', 'median'))
                item['deepmd_over_new'] = {'of': faster, 'least': by_least, 'median': by_median,
                                           'both_go_into_the_readme': abs(by_least / by_median - 1) > APART}
            if 'old' in item:
                item['new_over_old'] = compared(item['new']['least'], item['old']['least'], item['beyond'])
    return summary


def void(samples, summary, block):
    """Why a block does not count, or None. The samples thrown away at the start of a slot are no part of it, nor are
    those of a round that was broken off and run again."""
    timed = [s for s in samples if s['block'] == block and not s['head'] and not s.get('run_again')]
    lost = sum(not s['counts'] for s in timed)
    if VOID_PART * lost > len(timed):
        return f'{lost} of {len(timed)} samples do not count'
    measured = [item['measured'] for item in summary.values() if item['block'] == block]
    if VOID_PART * measured.count(False) > len(measured):
        return f'{measured.count(False)} of {len(measured)} cases are not measured'
    # In C only DeePMD-kit's cases have a ratio, and each is needed
    needed = [case for case in map(name, DEEPMD['C']) if case in summary] if block == 'C' else []
    if without := [case for case in needed if not summary[case]['measured']]:
        return f'of the cases with a ratio these are not measured: {", ".join(without)}'
    return None


def closed(record):
    """The record of a session as its driver would have closed it, if that was gone without an end: made from the
    session.json of its work directory. One with an end is returned as it is. ValueError while the driver lives: one
    that waits in a pause has no program and no lane either."""
    if 'ended' in record:
        return record
    if 'python' in quiet.processes().get(record['pid'], {}).get('name', '').lower():
        raise ValueError(f'that session has not ended: its driver runs, process {record["pid"]}')
    samples = [{**s, 'counts': False, 'why': [*s['why'], 'its round was not finished']}
               if s['counts'] and f'{s["block"]}{s["round"]}' not in record['complete'] else s for s in record['samples']]
    blocks = tuple(record['does_not_count'])
    # A number is a text as a key of JSON
    summary = summarize(samples, blocks, left_tables={int(natoms): left for natoms, left in record['left_tables'].items()})
    return {**record, 'samples': samples, 'summary': summary, 'ended_because': 'the driver was gone, without an end',
            'does_not_count': {block: void(samples, summary, block) for block in blocks}}


def sampled_runs(starts):
    """[(name of the record, whether with --again)] of the runs that got as far as samples, by the lines of starts.txt."""
    found = [re.fullmatch(f'run (.+?) {SAMPLED}(, again after .+)?', line) for line in starts]
    return [(line[1], line[2] is not None) for line in found if line]


def blocks_again(first, starts):
    """The blocks of a first session that are run once more, all that do not count. `first` is its record, `starts` the
    lines of starts.txt."""
    if any(again for _, again in sampled_runs(starts)):
        raise ValueError('a second session has samples already; there is no third')
    if first.get('again'):
        raise ValueError(f'that is no first session; --again takes the one that this was after: {first["again"]["record"]}')
    if 'does_not_count' not in first:
        raise ValueError('that record has no times. Only if the process of its driver is gone without an end, --again '
                         'takes the session.json of its work directory')
    if 'ended' not in first and any(line.startswith(f'run {first["record"]} ended: ') for line in starts):
        raise ValueError(f'that session ended later; --again takes {first["record"]}')
    if (first['record'], False) not in sampled_runs(starts):
        raise ValueError('that is no first session with samples; without one the next is a plain run')
    blocks = tuple(block for block, why in closed(first)['does_not_count'].items() if why)
    if not blocks:
        raise ValueError('no block of that record is run again')
    return blocks


def energy_alike(text, value, case):
    """Whether the energy LAMMPS printed for `case` is `value`: to the digits printed, give or take one in the last, or
    for DeePMD-kit's float32 model within its limit and the rounding of the print."""
    digits, _, power = text.lower().partition('e')
    unit = 10.0 ** (int(power or 0) - len(digits.partition('.')[2]))
    off = abs(float(text) - value)
    if case['precision'] == F32:
        return off <= DEEPMD_F32_ENERGY * case['natoms'] + unit / 2
    return off <= unit * 1.001


# --- lanes and files ---------------------------------------------------------------------------

class Lanes:
    """The folders of lane.sh, taken and given back by this process: all of them or none."""

    def __init__(self, folder, clock=quiet.Clock):
        self.folder, self.clock, self.held = folder, clock, []

    def taken(self):
        """Why they cannot be taken now, or None."""
        others = [lane for lane in LANES if lane not in self.held and (self.folder / lane).exists()]
        return f'a lane is held by another: {others[0]}' if others else None

    def take(self):
        for lane in LANES:
            if lane not in self.held:
                try:
                    (self.folder / lane).mkdir()
                except FileExistsError:
                    self.give_back()
                    return f'a lane is held by another: {lane}'
                self.held.append(lane)
            owner = f'omni-timing pid {os.getpid()} {time.strftime("%F %T")} timings_in_turn.py\n'
            (self.folder / lane / 'owner').write_text(owner)
        return None

    def give_back(self, but_the_card=False):
        """Returns those that could not be given back; they stay in `held`, and the next call tries again."""
        failed = []
        for lane in [lane for lane in self.held if not (but_the_card and lane == LANES[0])]:
            for _ in range(20):             # a reader may have the owner file open
                try:
                    if (self.folder / lane).exists():
                        (self.folder / lane / 'owner').unlink(missing_ok=True)
                        (self.folder / lane).rmdir()
                    self.held.remove(lane)
                    break
                except OSError:
                    self.clock.sleep(0.5)
            else:
                failed.append(lane)
        return failed


def files_of(args):
    """Every file that is run or read, by a label without a path of this machine."""
    files = {'rule': args.rule, 'busy check': args.busy_check, 'new evaluator': args.new / 'omnimd-native-gpu-eval.exe',
             'new engine': args.new / 'omnimd-mlmd.exe', 'old evaluator': args.old / 'omnimd-native-gpu-eval.exe',
             'provenance.py': HERE.parent / 'scripts' / 'local' / 'provenance.py', **SCRIPTS}
    for model, folder in FOLDERS.items():
        folder = args.water / folder
        files[f'{model} manifest'] = folder / 'manifest.json'
        models = json.loads(files[f'{model} manifest'].read_text(encoding='utf-8'))
        files[f'{model} native'] = folder / f'{models["models"][F64]}.native.json'
        files[f'{model} reference'] = folder / 'deepmd-ref-float64.jsonl'
        for precision in (F64, F32):
            files[f'{model} {precision} nets'] = folder / f'{models["models"][precision]}.pth'
            files[f'{model} {precision} tables'] = folder / f'{models["compressed_models"][precision]}.pth'
        files.update({f'{model} {n}': folder / f'water-{n}.jsonl' for n in SIZES})
    files.update({'hap manifest': args.hap / 'manifest.json', 'hap native': args.hap / 'model-0.native.json',
                  'hap frames': args.hap / 'frames.jsonl', 'hap reference': args.hap / 'deepmd-ref-model-0.jsonl',
                  f'hap {F64} nets': args.hap_pb})
    return files


def changed(found, manifest):
    """What is not as the manifest names it. No answer is not the same."""
    labels = [k for k in ('image', 'driver', 'commit') if not found[k] or found[k] != manifest[k]]
    return labels + [k for k in {**manifest['files'], **found['files']}
                     if found['files'].get(k) != manifest['files'].get(k)]


def other_than_first(manifest, first):
    """What the manifest of a second session names otherwise than that of the first, whose times were known by then."""
    return changed(manifest, first['manifest']) + ['looks'] * (manifest['looks'] != first['manifest']['looks'])


def not_named(checkout):
    """Why no commit names the new build, whose checkout provenance.py describes, or None."""
    if checkout['dirty'] is None or not checkout['commit']:
        return 'git gave no answer for the checkout of the new build'
    if checkout['dirty']:
        return 'the checkout of the new build has changes: ' + ', '.join(line.strip() for line in checkout['changes'])
    return None


def json_lines(path):
    with open(path, encoding='utf-8') as file:
        return [json.loads(line) for line in file if line.strip()]


# --- the programs ------------------------------------------------------------------------------

class Programs:
    """The commands, each as a launch for `quiet.Program`, and what the output says. A program is 'new', 'old' or a slot of
    DeePMD-kit, which in C gives the skin."""

    def __init__(self, files, image, work, own):
        self.files, self.image, self.work, self.own, self.count = files, image, work, own, 0
        manifest = json.loads(files['hap manifest'].read_text(encoding='utf-8'))
        self.hap_types = manifest['type_map']
        self.hap_atoms = [f['natoms'] for f in manifest['frames']]

    def stem(self, program, what):
        self.count += 1
        return str(self.work / f'{self.count:04d}-{program}-{what}'.replace(' ', '-'))

    def frame(self, case):
        """The frame of a case: in block C the first of the test frames with so many atoms."""
        if case['block'] == 'C':
            return json_lines(self.files['hap frames'])[self.hap_atoms.index(case['natoms'])]
        return json_lines(self.files[f'{case["model"]} {case["natoms"]}'])[0]

    def evaluate(self, program, model, natoms, precision, tables, bench=0, frames=None):
        """The evaluator on one frame, or for the HAP model on all test frames (natoms None), or on a file of `frames`."""
        command = [self.files[f'{program} evaluator'], self.files[f'{model} native'], '--precision', precision]
        command += ['--compress', '0.5'] if tables else []
        command += ['--bench', bench] if bench else []
        # One file for all: the evaluation of the largest frame has 10 MB
        return {'command': command, 'out': str(self.work / 'evaluation.jsonl'),
                'err': self.stem(program, f'{key(model, natoms, precision, tables)}.err'),
                'stdin': frames or self.files[f'{model} {natoms or "frames"}'], 'mask': PROGRAM_MASK}

    def prepare(self, program, case, amount):
        """The launch of a sample. `amount`: evaluations, or for LAMMPS (untimed, timed) steps, or the engine's steps."""
        if is_deepmd(program):
            return self.lammps(program, case, *amount)
        if case['block'] == 'C':
            return self.engine(program, case, amount)
        return self.evaluate(program, case['model'], case['natoms'], case['precision'], case['tables'], amount)

    def lammps(self, program, case, untimed, timed):
        stem = self.stem(program, name(case))
        frame, inside = self.frame(case), Path(stem).name
        types = self.hap_types if case['block'] == 'C' else ['O', 'H']
        model = self.files[f'{case["model"]} {case["precision"]} {"tables" if case["tables"] else "nets"}'].resolve()
        Path(f'{stem}.data').write_text(lammps_case.data_file(frame, types), newline='\n')
        Path(f'{stem}.in').write_text(lammps_case.input_file(
            f'/out/{inside}.data', f'/model/{model.name}', types, untimed, timed,
            SKINS[program] if case['block'] == 'C' else None), newline='\n')
        # The image runs as root, which Open MPI refuses unless told otherwise
        variables = ['OMPI_ALLOW_RUN_AS_ROOT=1', 'OMPI_ALLOW_RUN_AS_ROOT_CONFIRM=1']
        variables += lammps_case.HAP_THREADS if case['block'] == 'C' else []
        return {'command': ['docker', 'run', '--rm', '--pull', 'never', '--name', self.own + inside.split('-')[0],
                            '--gpus', 'all', *(word for variable in variables for word in ('-e', variable)),
                            '-v', f'{model.parent.as_posix()}:/model:ro', '-v', f'{self.work.resolve().as_posix()}:/out',
                            '-w', '/out', self.image, 'lmp', '-in', f'/out/{inside}.in', '-log', f'/out/{inside}.log'],
                'out': f'{stem}.out', 'err': f'{stem}.err', 'stdin': None, 'mask': None}

    def engine(self, program, case, steps):
        stem, frame = self.stem(program, name(case)), self.frame(case)
        runtime = {**({'precision': F32} if case['precision'] == F32 else {}),
                   **({'compress_min_distance': 0.5} if case['tables'] else {})}
        # As hap_md.py
        request = {'options': {'native_model': str(self.files['hap native'].resolve()), 'device': 'cuda:0',
                               'gpu_runtime': runtime},
                   'frame': frame, 'masses': [MASS[s] for s in frame['species']], 'remove_center_of_mass': True,
                   'initialize_velocities': {'temperature_kelvin': 300.0, 'seed': 20261329, 'rescale_to_temperature': True},
                   'ensemble': {'kind': 'nvt_csvr', 'temperature_kelvin': 300.0, 'tau_fs': 50.0, 'seed': 1},
                   'timestep_fs': TIMESTEP_FS, 'steps': steps, 'sample_every': SAMPLE_EVERY}
        Path(f'{stem}.json').write_text(json.dumps(request))
        return {'command': [self.files[f'{program} engine'], 'run', f'{stem}.json', f'{stem}.jsonl'],
                'out': f'{stem}.out', 'err': f'{stem}.err', 'stdin': None, 'mask': PROGRAM_MASK}

    def read(self, program, case, amount, ended):
        """(ms per evaluation or step, or None; why the sample does not count; what else the output says)"""
        facts = {'output': Path(ended.err).stem}
        if ended.poll():
            return None, [f'the program failed: exit code {ended.poll()}'], facts
        read = self.read_lammps if is_deepmd(program) else self.read_engine if case['block'] == 'C' else self.read_evaluator
        ms, why, more = read(case, amount, ended)
        return ms, why, {**facts, **more}

    def read_evaluator(self, case, amount, ended):
        lines = Path(ended.err).read_text(encoding='utf-8', errors='replace').splitlines()
        timed = next((json.loads(line) for line in lines if line.startswith('{') and 'ms_per_eval' in line), None)
        if timed is None:
            return None, ['the program failed: no time in its output'], {}
        why = []
        if case['tables'] and timed['table_fallbacks']:
            why.append('the frame left the tables')
        if any('more neighbors than sel' in line for line in lines):
            why.append('the frame was cut at sel')
        return timed.pop('ms_per_eval'), why, timed

    def read_engine(self, case, amount, ended):
        """The engine's own time of its steps: every step and the frames written after them, without loading, the first
        evaluation and the first frame. It has four decimals of a ms, 0.03 % of the shortest step known (0.147 ms)."""
        path = Path(ended.err).with_suffix('.jsonl')
        with open(path, encoding='utf-8') as file:
            last = json.loads((deque(file, maxlen=1) or ['{}'])[0])
        if last.get('kind') != 'completed' or last.get('final_step') != amount:
            return None, ['the program failed: its trajectory is not complete'], {}
        rate = ENGINE_RATE.search(Path(ended.err).read_text(encoding='utf-8', errors='replace'))
        if rate is None or int(rate[1]) != amount:
            return None, ['the program failed: no time in its output'], {}
        why = ['a frame was cut at sel'] if last.get('truncated_evaluations') else []
        return float(rate[2]), why, {'trajectory': path.name}

    def read_lammps(self, case, amount, ended):
        path = Path(ended.err).with_suffix('.log')
        runs = lammps_case.read_log(path.read_text(encoding='utf-8', errors='replace')) if path.exists() else []
        if [run['steps'] for run in runs] != list(amount):
            return None, ['the program failed: its runs are not complete'], {}
        why = []
        if case['block'] != 'C':
            if any(run['builds'] != 0 for run in runs):
                why.append('the held run rebuilt its neighbor list')
            if any(not abs(float(row['Temp']) - HELD_KELVIN) <= HELD_WITHIN for run in runs for row in run['rows']):
                why.append('the held run left 300 K')
        return runs[1]['loop_s'] / runs[1]['steps'] * 1e3, why, {
            'energy': runs[0]['rows'][0]['E_pair'], 'neighbor_list_builds': [run['builds'] for run in runs]}

    # --- against DeePMD-kit on the CPU ---
    def references(self, only=None):
        """[(model, atoms)] that have a reference: the water models at some sizes, the HAP model with all its frames."""
        sizes = [(model, r['natoms']) for model in FOLDERS for r in json_lines(self.files[f'{model} reference'])]
        return [(m, n) for m, n in sizes if only is None or n in only] + [('hap', None)]

    def differences(self, model, natoms, ended):
        """The largest errors of an untimed evaluation."""
        if ended.poll():
            raise End(f'agreement: the evaluator failed, exit code {ended.poll()}')
        # Outside its tables it computes with the nets, and the tables would pass on those numbers
        said = Path(ended.err).read_text(encoding='utf-8', errors='replace')
        for warning in (LEFT_TABLES, 'more neighbors than sel'):
            if warning in said:
                raise End(f'agreement: the evaluator said of a frame of {model}: {warning}')
        found, wanted = json_lines(ended.out), json_lines(self.files[f'{model} reference'])
        if natoms is not None:
            wanted = [r for r in wanted if r['natoms'] == natoms]
        if len(found) != len(wanted):
            raise End(f'agreement: {len(found)} evaluations for {len(wanted)} references')
        worst = [errors(e, r) for e, r in zip(found, wanted)]
        return {k: max(w[k] for w in worst) for k in ('energy_per_atom', 'force_max')}

    def energy(self, case):
        """DeePMD-kit's CPU energy of the frame of a case, None where there is no reference."""
        references = json_lines(self.files[f'{case["model"]} reference'])
        if case['block'] == 'C':
            return references[self.hap_atoms.index(case['natoms'])]['energy']
        return next((r['energy'] for r in references if r['natoms'] == case['natoms']), None)

    # --- the tables in the dynamics of C, of which the engine does not say when a step left them ---
    def dynamics(self, trajectory):
        """The evaluator with tables on the sampled frames of a run of the engine."""
        frames = self.work / f'{trajectory}.frames'
        with open(frames, 'w', encoding='utf-8', newline='\n') as file:
            file.writelines(json.dumps(record['frame']) + '\n' for record in json_lines(self.work / trajectory)
                            if record.get('kind') == 'frame')
        return self.evaluate('new', 'hap', None, F64, True, frames=frames)

    def left_tables(self, ended):
        if ended.poll() or not json_lines(ended.out):
            raise End(f'the frames of C against the tables: no evaluation, exit code {ended.poll()}')
        return LEFT_TABLES in Path(ended.err).read_text(encoding='utf-8', errors='replace')


# --- the session (sections 4 and 5) ------------------------------------------------------------

def without_times(record):
    """What may be shown of a session that runs, a trial or a dry run: what counts and why, nothing that was measured and
    no time of day, from which it could be told."""
    shown = ('block', 'round', 'slot', 'case', 'head', 'repeat', 'run_again', 'counts', 'why')
    hidden = ('numbers', 'summary', 'does_not_count', 'starts', 'started', 'ended', 'at', 'from', 'to', 'time')

    def strip(value):
        if isinstance(value, dict):
            return {k: strip(v) for k, v in value.items() if k not in hidden}
        return [strip(v) for v in value] if isinstance(value, list) else value
    return strip({**record, 'samples': [{k: s[k] for k in shown if k in s} for s in record['samples']]})


class Session:
    """`unchanged` raises End if a file, the image or the driver is not the one of the manifest. `hidden`: the record has
    no times after the end either. `between`: looks between the samples only. `pairs`: of the trial. `sampled` is called
    before the first sample. Nothing that is printed tells a time."""

    def __init__(self, machine, programs, lanes, unchanged, out, work, clock=quiet.Clock, start=quiet.Program,
                 blocks=tuple(ROUNDS), only=None, hidden=False, between=False, pairs=TRIAL_PAIRS, sampled=lambda: None):
        self.machine, self.programs, self.lanes, self.unchanged = machine, programs, lanes, unchanged
        self.out, self.work, self.clock, self.start = out, work, clock, start
        self.blocks, self.only, self.hidden, self.between = blocks, only, hidden, between
        self.pairs, self.sampled = pairs, sampled
        self.watching, self.clocked = not between, True
        self.samples, self.looks, self.numbers, self.place = [], [], {}, {}
        self.looked = self.began = self.first = self.running = None
        self.row, self.card_left = 0, False
        self.record = {'started': stamp(), 'pid': os.getpid(), 'looks': LOOKS[between], 'waits': [], 'pauses': [], 'disturbed': [],
                       'complete': [], 'agreement': {}, 'left_tables': {}, 'driver_logging_errors': 0,
                       'largest_of_others': {'card': 0.0, 'cores': 0.0}, 'looks_without_answer': {'card': 0, 'containers': 0}}
        self.open = {}      # {'card' or 'containers': the last look without its answer}, until one settles it

    def log(self, text):
        print(text, flush=True)

    def save(self):
        """The times go into the work directory only, until a `run` with samples has ended (section 6)."""
        summary = summarize(self.samples, self.blocks, self.only, self.record['left_tables'])
        full = {**self.record, 'numbers': self.numbers, 'samples': self.samples, 'summary': summary,
                'does_not_count': {block: void(self.samples, summary, block) for block in self.blocks}}
        self.write(self.work / 'session.json', full)
        # Without a sample it is no session, and the numbers of the pilot would tell times
        self.write(self.out, full if 'ended' in full and self.samples and not self.hidden else without_times(full))

    def write(self, path, record):
        partial = path.with_suffix('.tmp')
        with open(partial, 'w', encoding='utf-8') as file:
            file.write(json.dumps(record, indent=1) + '\n')
            file.flush()
            os.fsync(file.fileno())
        for _ in range(20):
            try:
                os.replace(partial, path)
                return
            except PermissionError:     # a reader holds it open; the next save has this data too
                self.clock.sleep(0.5)
        self.log(f'could not replace {path.name}; the data is in {partial.name}')

    # --- the watcher ---
    def look(self, sample=None, container=False):
        self.looks = [*self.looks[-99:], self.machine.look(container)]
        self.looked = self.clock.now()
        action, why = quiet.verdict(self.looks, self.began)
        look, largest = self.looks[-1], self.record['largest_of_others']
        largest.update({k: max(largest[k], look[k] or 0.0) for k in largest})   # R of the rule comes from the first dry run's
        self.record['driver_logging_errors'] = max(self.record['driver_logging_errors'], look['logging_errors'])
        for what, missed in self.record['looks_without_answer'].items():
            if look[what] is None:
                self.open[what] = look['at']
                self.record['looks_without_answer'][what] = missed + 1
        if why:
            self.log(f'seen: {why}; card {look["card"]} % {self.machine.name_of(look["card_pid"])}, cores {look["cores"]}, '
                     f'containers {look["containers"]}, {look["missing"]}')
            if why == quiet.LOAD:
                self.log('most processors: ' + ', '.join(f'{name} {cores:.2f}' for name, cores in quiet.loaded_by(self.looks)))
        if action not in (quiet.GO, quiet.UNKNOWN):     # an open look takes nothing yet
            # Every sample that overlaps the seconds this is about, but for a rounding: also one that ended after its last
            # look had come too early to count the loads, or before the answer came
            known, since = self.looks[-2]['known_to'], {why: math.inf}
            if why in quiet.ANSWERS:
                since[why] = known[quiet.ANSWERS[why]]
            elif action == quiet.SPOILT:
                since[why] = look['at'] - (quiet.loaded(self.looks) if why == quiet.LOAD else look['span_s'])
            if action == quiet.SPOILT and look['span_s'] and (look['card'] or 0.0) > quiet.RUN_CARD_PERCENT:
                since[quiet.CARD] = known['card']       # also beside another reason, which may be about a shorter time
            for reason, began in since.items():
                for one in [sample] * (sample is not None) + [s for s in self.samples if s['span'][1] > began + 1e-3]:
                    one['counts'] = False
                    if reason not in one['why']:
                        one['why'].append(reason)
        for what in [what for what, at in self.open.items() if look['known_to'][what] >= at]:
            del self.open[what]
            self.log(f'answered again: {what}, {"with what was seen" if self.found(what) else "nothing found"}')
        return action, why

    def found(self, what):
        """Whether the last answer says something against the samples."""
        look = self.looks[-1]
        return bool(look['containers']) if what == 'containers' else (look['card'] or 0.0) > quiet.RUN_CARD_PERCENT

    def check(self):
        """A look between the samples."""
        action, why = self.look()
        if action >= quiet.PAUSE:
            self.settle((action, why))

    def finish(self):
        """Looks until nothing more can be found against the samples that ended: the last look may have come too early
        to count the loads or may be open, and a load may still become one of 10 s."""
        end = self.samples[-1]['span'][1] if self.samples else self.looks[-1]['at']
        while (self.looks[-1]['span_s'] == 0 or 0 < quiet.loaded(self.looks) < quiet.LOAD_S
               or quiet.open_since(self.looks) < end):
            self.clock.sleep(quiet.LOOK_S)
            self.check()

    def attend(self, launch, sample, container):
        """Runs a program to its end and looks at the machine meanwhile. Returns it and the worst that was seen."""
        started, worst = self.clock.now(), (quiet.GO, None)
        self.running = self.start(**launch)
        if not self.running.held() and self.running.poll() is None:
            raise End('a program is not held to its cores')
        while self.running.poll() is None:
            self.clock.sleep(POLL_S)
            if self.clock.now() - started >= HANG_S:
                raise End(f'a program hangs and was left running: {Path(launch["err"]).stem}')
            if self.clocked:
                sample['card'].append(self.machine.state())
            if self.watching and self.clock.now() - self.looked >= quiet.LOOK_S:
                worst = max(worst, self.look(sample, container), key=lambda seen: seen[0])
        if container and self.running.poll():
            self.card_left = True       # until Docker says otherwise, also if it cannot be asked
            left = self.machine.outlived()
            if left is None or left:
                raise End('a container outlived its client' if left else 'Docker does not say whether a container of '
                          'this session still runs')
            self.card_left = False
        ended, self.running = self.running, None
        return ended, max(worst, self.look(sample, container), key=lambda seen: seen[0])

    def settle(self, seen):
        """Acts on what was seen during a sample."""
        action, why = seen
        if action == quiet.SPOILT:
            self.row += why != quiet.CARD       # the card has a rule of its own, two looks in a row
        elif action < quiet.SPOILT:         # also with an open look: that takes nothing by itself
            self.row = 0
        if self.row == SPOILT_IN_A_ROW:
            action, why = max(action, quiet.PAUSE), f'three samples in a row: {why}'
        if action == quiet.END:
            raise End(why)
        if action == quiet.PAUSE:
            raise Pause(why)

    def wait_for_quiet(self):
        """Waits for all starting conditions, then takes the lanes."""
        wait = {'from': stamp(), 'why': []}
        self.record['waits'].append(wait)
        while True:
            self.looks = [*self.looks[-99:], self.machine.look(alone=True)]
            look = self.looks[-1]
            why = quiet.ends(look)
            # Before the first start a silent Docker is only waited for; a lost driver does not come back into the looks
            if why and (look['stop'] is not None or look['driver_lost'] or self.first is not None):
                raise End(why)
            if self.first is not None and self.clock.now() - self.first >= SESSION_S:
                raise End('6 h of clock')
            facts = self.machine.start_facts()
            why = quiet.may_start({**facts, 'game': ''}, self.looks) or self.lanes.taken()
            if why is None:
                game = self.machine.game()
                if game:
                    self.log(f'a game: {game}')
                why = quiet.may_start({**facts, 'game': game}, self.looks) or self.lanes.take()
            if why is None:
                break
            if why not in wait['why']:
                wait['why'].append(why)
                self.log(f'waits: {why}')
                self.save()
            self.clock.sleep(quiet.LOOK_S)
        # From the last look and not from now: a key pressed during the game check must be found by the next one
        self.looked = self.began = self.looks[-1]['at']
        self.first = self.began if self.first is None else self.first
        self.row, self.open, wait['to'] = 0, {}, stamp()
        self.log('the machine is quiet; the session goes')

    # --- samples ---
    def amount(self, program, case):
        if case['block'] == 'C' and not is_deepmd(program):
            return DYNAMICS_OMNIMD
        return self.numbers[f'{program} {name(case)}']

    def before(self):
        if self.clock.now() - self.first >= SESSION_S:
            raise End('6 h of clock')
        if self.clock.now() - self.looked >= quiet.LOOK_S:     # every sample ends with a look
            self.check()

    def sample(self, slot, case, head=False, repeat=False):
        """One sample, kept in the record and returned whatever becomes of it."""
        self.before()
        if not self.samples:
            self.sampled()
        program = slot.removesuffix(' again')
        amount = self.amount(program, case)
        sample = {**self.place, 'slot': slot, 'case': name(case), 'head': head, 'repeat': repeat, 'at': stamp(),
                  'amount': amount, 'ms': None, 'card': [], 'why': []}
        started = self.clock.now()
        try:
            ended, seen = self.attend(self.programs.prepare(program, case, amount), sample, is_deepmd(program))
            sample['ms'], why, sample['said'] = self.programs.read(program, case, amount, ended)
            sample['why'] += why
        except BaseException as error:
            sample['why'].append(str(error) or repr(error))
            raise
        finally:
            faults, sample['card'] = quiet.card_faults(sample['card'], not is_deepmd(program)) if self.clocked else ([], None)
            sample['why'] += faults
            sample['counts'] = not sample['why'] and not head
            sample['span'] = [started, self.looks[-1]['at']]
            self.samples.append(sample)
            self.save()
        verdict = 'valid' if not sample['why'] else 'not valid: ' + '; '.join(sample['why'])
        self.log(f'{slot}, {name(case)}{", thrown away" if head else ""}: {verdict}')
        self.settle(seen)
        return sample

    def round(self, block, number):
        self.place, since = {'block': block, 'round': number}, len(self.samples)
        for slot, cases in round_plan(block, number, self.only):
            self.sample(slot, cases[0], head=True)
            for case in cases:
                self.sample(slot, case)
        self.finish()
        # A load is found late, so a sample may be lost after it ended
        by_name = {name(case): case for case in cases_of('new', block)}
        lost = [(s['slot'], by_name[s['case']]) for s in self.samples[since:] if not s['head'] and not s['counts']]
        last = None
        for slot, case in lost:
            if slot != last:
                self.sample(slot, case, head=True)
            self.sample(slot, case, repeat=True)
            last = slot
        if lost:
            self.finish()

    def tables(self):
        """Whether the sampled frames of a run of each size in C left the tables."""
        for case in cases_of('new', 'C', self.only):
            run = next((s for s in self.samples if s['slot'] == 'new' and s['case'] == name(case) and s['counts']), None)
            if run and case['tables'] and case['natoms'] not in self.record['left_tables']:
                left = self.untimed(f'the tables of C, {case["natoms"]} atoms',
                                    lambda: self.programs.dynamics(run['said']['trajectory']), self.programs.left_tables)
                self.record['left_tables'][case['natoms']] = left

    # --- agreement and pilot ---
    def untimed(self, what, prepare, read, container=False):
        """Something that is no sample, under the same watcher; again if it was disturbed."""
        while True:
            self.before()
            seen_by = {'at': stamp(), 'what': what, 'card': [], 'why': []}
            ended, seen = self.attend(prepare(), seen_by, container)
            # It is no sample that could be lost later, so what is open now is settled first; not what a slow Docker leaves open
            # after its end
            missed = dict(self.open)
            while seen[0] < quiet.SPOILT and any(self.looks[-1]['known_to'][what] < at for what, at in missed.items()):
                self.clock.sleep(quiet.LOOK_S)
                seen = max(seen, self.look(seen_by), key=lambda one: one[0])
            if seen[0] >= quiet.SPOILT:
                self.record['disturbed'].append({k: seen_by[k] for k in ('at', 'what', 'why')})
            self.settle(seen)
            if seen[0] < quiet.SPOILT:
                return read(ended)

    def number(self, program, case, amount):
        """ms of a pilot run, and what it said."""
        what = f'pilot of {program}, {name(case)}'
        ms, why, said = self.untimed(what, lambda: self.programs.prepare(program, case, amount),
                                     lambda ended: self.programs.read(program, case, amount, ended), is_deepmd(program))
        if why:
            raise End(f'{what}: {"; ".join(why)}')
        return ms, said

    def agreement(self):
        models = {case['model'] for block in self.blocks for case in OMNIMD[block]}
        for model, natoms in [pair for pair in self.programs.references(self.only) if pair[0] in models]:
            limits = LIMITS['hap' if model == 'hap' else 'water']
            for program in ('new',) if model == 'hap' else ('new', 'old'):
                for (precision, tables), (energy, force) in limits.items():
                    what = f'{program} {key(model, natoms or "all", precision, tables)}'
                    found = self.untimed(f'agreement of {what}',
                                         lambda: self.programs.evaluate(program, model, natoms, precision, tables),
                                         lambda ended: self.programs.differences(model, natoms, ended))
                    self.record['agreement'][what] = found
                    if not (found['energy_per_atom'] <= energy and found['force_max'] <= force):
                        raise End(f'agreement missed: {what}')
        # DeePMD-kit's own energies on the card; the same starts are its pilot
        for block, slot in [(block, slot) for block in self.blocks for slot in SLOTS[block] if is_deepmd(slot)]:
            for case in cases_of(slot, block, self.only):
                ms, said = self.number(slot, case, (UNTIMED_STEPS, PILOT_STEPS))
                wanted, what = self.programs.energy(case), f'{slot} {name(case)}'
                if wanted is not None:
                    self.record['agreement'][what] = {'printed': said['energy'], 'reference': wanted}
                    if not energy_alike(said['energy'], wanted, case):
                        raise End(f'agreement missed: {what}')
                self.numbers[what] = (DYNAMICS_UNTIMED, dynamics_steps(ms)) if block == 'C' else (
                    UNTIMED_STEPS, deepmd_steps(ms, BETWEEN_SECONDS if self.between else MOST_SECONDS))
        self.save()

    def pilot(self):
        for block in [block for block in self.blocks if block != 'C']:
            for case in cases_of('new', block, self.only):
                for program in ('new', 'old'):
                    self.numbers[f'{program} {name(case)}'] = evaluations(self.number(program, case, PILOT_EVALUATIONS)[0])
        self.save()

    def cost(self, program, case, pilot):
        """What the watcher costs a program, by pairs of samples with it and without: the median of their ratios minus 1,
        its standard error (that of a median, 1.25 times that of a mean) and the number of pairs."""
        self.watching, self.clocked, pairs = not self.between, True, []     # both may be off since the program before
        amount = evaluations(self.number(program, case, pilot)[0], TRIAL_SECONDS)
        self.numbers[f'{program} {name(case)}'] = (UNTIMED_STEPS, amount) if is_deepmd(program) else amount
        self.sample(program, case, head=True)

        def good():
            return [p for p in pairs if p[True]['counts'] and p[False]['counts']]
        while len(good()) < self.pairs and len(pairs) < 2 * self.pairs:
            pair = {}
            for watched in (True, False) if len(pairs) % 2 == 0 else (False, True):
                self.watching, self.clocked = watched and not self.between, watched
                pair[watched] = self.sample(program, case)
            pairs.append(pair)
            if len(good()) >= self.pairs:
                self.finish()       # may still take one; then the loop goes on
        if len(good()) < self.pairs:
            raise End(f'the trial has no {self.pairs} good pairs of {program}')
        ratios = [p[True]['ms'] / p[False]['ms'] for p in good()]
        return {'cost': statistics.median(ratios) - 1, 'error': 1.25 * statistics.stdev(ratios) / math.sqrt(len(ratios)),
                'pairs': len(ratios)}

    def trial(self):
        """The cost for both programs, 192 atoms in float32 with tables. With looks between the samples only, that of the
        clock readings, which stay. Shows ratios only."""
        self.place, case = {'block': 'A', 'round': 0}, grid('A', 'se_e2_a', (192,), (F32,), (True,))[0]
        costs = self.record['watcher_costs'] = {
            program: self.cost(program, case, pilot)
            for program, pilot in (('new', PILOT_EVALUATIONS), ('deepmd', (UNTIMED_STEPS, PILOT_STEPS)))}
        self.log(f'{said_of(costs)}: {after_trial(costs, self.pairs, self.between)}')

    # --- from start to end ---
    def good(self):
        """Whether every case of a dry run has a sample that counts (a repeat may have made one good) and kept to its
        tables."""
        counted = {(s['slot'], s['case']) for s in self.samples if s['counts']}
        return counted >= {(s['slot'], s['case']) for s in self.samples} and not any(self.record['left_tables'].values())

    def drop(self, since, why):
        """The samples of a round that is not complete do not count."""
        for sample in self.samples[since:]:
            if sample['counts']:
                sample['counts'] = False
                sample['why'].append(why)

    def give_back(self, but_the_card=False):
        """Gives the lanes back; what stays taken, or ''."""
        failed = self.lanes.give_back(but_the_card)
        said = f'the lanes {", ".join(failed)} could not be given back' if failed else ''
        if failed:
            self.log(said)
        return said

    def pause(self, why):
        self.log(f'pause: {why}')
        self.give_back()
        self.record['pauses'].append({'at': stamp(), 'why': why})
        self.save()
        if len(self.record['pauses']) == PAUSES:
            raise End(f'the third pause: {why}')
        self.wait_for_quiet()

    def go(self, stages):
        """Runs [(name, function)] to the end; True if all were completed."""
        try:
            self.wait_for_quiet()
            for stage, function in stages:
                while stage not in self.record['complete']:
                    since = len(self.samples)
                    try:
                        self.unchanged()
                        function()
                        self.record['complete'].append(stage)
                        self.save()     # for `closed`
                    except Pause as why:
                        self.drop(since, 'its round was broken off')
                        self.pause(str(why))        # ends the session if it is the third
                        for sample in self.samples[since:]:
                            sample['run_again'] = True
                    except BaseException:
                        self.drop(since, 'its round was not finished')
                        raise
            self.record['ended_because'] = 'complete'
            return True
        except End as why:
            self.record['ended_because'] = str(why)
            return False
        except BaseException:
            self.record['ended_because'] = traceback.format_exc(limit=1).splitlines()[-1]
            raise
        finally:
            # A program that hangs or a container left behind still has the card, so its lane stays, for a person to remove
            hangs = self.running is not None and self.running.poll() is None
            if left := self.give_back(but_the_card=hangs or self.card_left):
                self.record['ended_because'] += f'; {left}'
            self.record['ended'] = stamp()
            self.log(f'ended: {self.record["ended_because"]}')
            self.save()


def stages(session, mode):
    if mode == 'trial':
        return [('trial', session.trial)]
    return [('agreement', session.agreement), ('pilot', session.pilot)] + [
        (f'{block}{r}', functools.partial(session.round, block, r))
        for block in session.blocks for r in range(1, (ROUNDS[block] if mode == 'run' else 1) + 1)] + [
        ('the tables of C', session.tables)]


def idle(machine, clock=quiet.Clock):
    """The readings behind the limits of a start, over ten minutes in which nobody touches the machine."""
    found = {'idle_s': [], 'cores': [], 'card': [], 'card_works': [], 'card memory': []}
    for _ in range(int(IDLE_S / quiet.LOOK_S)):
        clock.sleep(quiet.LOOK_S)
        readings = {**machine.look(alone=True), **machine.start_facts()}
        for what, values in found.items():
            values.append(readings[what])
    told = {what: [v for v in values if v is not None] for what, values in found.items()}
    return {what: {'no answer': len(found[what]) - len(v), **({'least': min(v), 'median': statistics.median(v),
                                                               'largest': max(v)} if v else {})} for what, v in told.items()}


def said_of(costs):
    return 'cost of the watcher: ' + ', '.join(f'{program} {found["cost"]:+.2%} (error {found["error"]:.2%}, '
                                               f'{found["pairs"]} pairs)' for program, found in costs.items())


def after_trial(costs, pairs, between):
    """What a trial decides (section 5)."""
    if any(2 * found['error'] > TRIAL_ERROR for found in costs.values()):
        return 'it decides nothing, ' + (f'the trial once more with --pairs {TRIAL_MORE_PAIRS}' if pairs < TRIAL_MORE_PAIRS
                                         else 'ask the lead')
    if all(abs(found['cost']) <= max(TRIAL_LIMIT, 2 * found['error']) for found in costs.values()):
        return 'it may look as the manifest says'
    return 'the unit stops, ask the lead' if between else 'make a manifest with --between and the trial once more'


def after_dry(record, valid):
    """What a dry run prints. R comes from the load of the first one, which is made again if it had a pause (section 9);
    one that is not valid may have ended early, before the largest load."""
    largest, pauses = record['largest_of_others'], len(record['pauses'])
    said = f'it had a pause ({pauses} in all)' if pauses else 'it had no pause'
    if pauses:
        said += ', so that load does not give R'
    elif not valid:
        said += ', but that load does not give R'
    return [f'largest load of other programs: card {largest["card"]:.1f} %, cores {largest["cores"]:.2f}', said,
            'valid' if valid else 'not valid']


def note(starts, text):
    """A line in the list of all starts beside the manifest."""
    with open(starts, 'a', encoding='utf-8', newline='\n') as file:
        file.write(text + '\n')


def provenance_command(files, toolchain, repo):
    """Without its time limits, which would end git, rustc or nvidia-smi by force. `repo`: that of the new build."""
    command = [sys.executable, files['provenance.py'], '--no-limit', '--repo', repo]
    command += ['--toolchain', toolchain] if toolchain else []
    for label in ('new evaluator', 'new engine', 'old evaluator'):
        command += ['--exe', f'{label}={files[label]}']
    return command


def main():
    sys.stdout.reconfigure(encoding='utf-8')
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('mode', choices=('idle', 'manifest', 'trial', 'dry', 'run'))
    parser.add_argument('out', type=Path)
    for option in ('rule', 'water', 'hap', 'hap-pb', 'new', 'new-repo', 'old', 'busy-check', 'locks', 'p3'):
        parser.add_argument(f'--{option}', type=Path, required=True)
    parser.add_argument('--image', required=True, help='the ID of the DeePMD-kit image')
    parser.add_argument('--toolchain', help='for the version of rustc in the record')
    parser.add_argument('--manifest', type=Path)
    parser.add_argument('--work', type=Path, required=True, help='a new directory for the raw output')
    parser.add_argument('--between', action='store_true', help='for a manifest: look between the samples only (section 5)')
    parser.add_argument('--again', type=Path, help='for a run: the record of the session whose blocks are run once more')
    parser.add_argument('--pairs', type=int, choices=(TRIAL_PAIRS, TRIAL_MORE_PAIRS), default=TRIAL_PAIRS,
                        help='for a trial: more if the first decided nothing (section 5)')
    args = parser.parse_args()
    if args.out.exists() or (args.work.exists() and any(args.work.iterdir())):
        parser.error('the record or the work directory is there already')
    session_mode = args.mode in ('trial', 'dry', 'run')
    if session_mode and not args.manifest:
        parser.error('--manifest is needed')
    if ((args.between and args.mode != 'manifest') or (args.again and args.mode != 'run')
            or (args.pairs != TRIAL_PAIRS and args.mode != 'trial')):
        parser.error('--between is for a manifest, --again for a run and --pairs for a trial')
    after, first = '', None
    if session_mode:
        starts = args.manifest.with_name('starts.txt')
        if args.again:
            after = f', again after {args.again.name}, sha256 {sha256(args.again)}'
        note(starts, f'{stamp()} {args.mode} {args.out.name}, manifest sha256 {sha256(args.manifest)}{after}')

    def refuse(why):
        """Ends a start before its first wait."""
        if session_mode:
            note(starts, f'{args.mode} {args.out.name} ended before it waited: {why}')
        parser.error(why)

    def allowed():
        """The blocks to run; ValueError if the runs before leave no such start."""
        lines = starts.read_text(encoding='utf-8').splitlines() if args.mode == 'run' else []
        if args.again:
            return blocks_again(first, lines)
        if sampled_runs(lines):
            raise ValueError('a first session has samples already; after it there is only --again')
        return tuple(ROUNDS)

    def sampled():
        try:
            allowed()       # another may have gone while this one waited
        except ValueError as error:
            raise End(str(error)) from error
        note(starts, f'{args.mode} {args.out.name} {SAMPLED}{after}')

    try:
        first = args.again and json.loads(args.again.read_text(encoding='utf-8'))
        blocks = allowed()
    except ValueError as error:
        refuse(str(error))
    args.work.mkdir(parents=True, exist_ok=True)
    # All programs have the environment of this one
    for variable in [v for v in os.environ if v.startswith('OMNIMD_')]:
        del os.environ[variable]
    if 'CUDA_PATH' in os.environ:
        os.environ['PATH'] = os.path.join(os.environ['CUDA_PATH'], 'bin') + os.pathsep + os.environ['PATH']

    own, files = f'omnimd-timing-{os.getpid()}-', files_of(args)
    machine = quiet.Machine(args.work, args.busy_check, args.p3, args.locks, own)
    if args.mode == 'idle':
        args.out.write_text(json.dumps(idle(machine), indent=1) + '\n', encoding='utf-8')
        return 0
    image = quiet.Question(['docker', 'image', 'inspect', '--format', '{{.Id}}', args.image],
                           str(args.work / 'docker-image'), quiet.Clock)
    made_with = json.loads(quiet.Question(provenance_command(files, args.toolchain, args.new_repo),
                                          str(args.work / 'provenance'), quiet.Clock).now(patience_s=600))
    checkout = made_with['checkout']        # that of the new build
    if why := not_named(checkout):
        refuse(why)

    def current():
        return {'image': image.now(patience_s=60).strip(), 'driver': machine.driver(), 'commit': checkout['commit'],
                'files': {label: sha256(path) for label, path in files.items()}}

    if args.mode == 'manifest':
        found = {**current(), 'looks': LOOKS[args.between]}
        args.out.write_text(json.dumps(found, indent=1) + '\n', encoding='utf-8')
        return 0
    manifest = json.loads(args.manifest.read_text(encoding='utf-8'))

    def unchanged():
        try:
            found = current()
        except Exception as error:  # noqa: BLE001  what cannot be compared is not the same
            raise End(f'the manifest could not be compared: {error!r}') from error
        if labels := changed(found, manifest):
            raise End(f'not what the manifest names: {", ".join(labels)}')

    try:
        unchanged()     # before the first wait, which can take hours
    except End as why:
        refuse(str(why))

    session = Session(machine, Programs(files, manifest['image'], args.work, own), Lanes(args.locks), unchanged, args.out,
                      args.work, blocks=blocks, only=DRY_SIZES if args.mode == 'dry' else None, hidden=args.mode != 'run',
                      between=manifest['looks'] == LOOKS[True], pairs=args.pairs, sampled=sampled)
    others = first and other_than_first(manifest, first)
    if others:
        after += f', NOT with the manifest of the first session: {", ".join(others)}'
        note(starts, f'{args.mode} {args.out.name}{after}')
    session.record.update(record=args.out.name, mode=args.mode, provenance=made_with,
                          manifest={'sha256': sha256(args.manifest), **manifest},
                          masks={'watcher': hex(quiet.WATCHER_MASK), 'programs': hex(PROGRAM_MASK)},
                          again=args.again and {'record': first['record'], 'sha256': sha256(args.again), 'others': others},
                          starts=starts.read_text(encoding='utf-8').splitlines())
    try:
        complete = session.go(stages(session, args.mode))
    finally:
        costs = session.record.get('watcher_costs')
        note(starts, f'{args.mode} {args.out.name} ended: {session.record["ended_because"]}'
             + (f'; {said_of(costs)}' if costs else ''))
    if args.mode == 'dry':
        print('\n'.join(after_dry(session.record, complete and session.good())))
    return 0 if complete else 1


if __name__ == '__main__':
    raise SystemExit(main())
