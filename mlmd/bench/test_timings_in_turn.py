"""Tests of the decisions of timings_in_turn.py with a false clock and false programs: no device, no Docker, no Windows.

    python -m unittest discover -s mlmd/bench -p "test_*.py"
"""
import ast
import collections
import contextlib
import ctypes
import functools
import importlib.util
import io
import itertools
import json
import math
import os
import subprocess
import sys
import tempfile
import unittest
import unittest.mock
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parent))
import hap_lammps
import lammps_case
import quiet_machine as quiet
import timings_in_turn as turn

SECRET_MS = 7.654321    # no record or print of a dry run may have it
# False readings from the limits, which the freeze of the rule may change
IDLE_CORES, IDLE_CARD, IDLE_MEMORY = 0.2 * quiet.START_CORES, 0.2 * quiet.START_CARD_PERCENT, 0.8 * quiet.START_MEMORY_BYTES
SOME_CARD = (quiet.RUN_CARD_PERCENT + quiet.RUN_CARD_AT_ONCE) / 2       # takes a sample, in two looks a pause
A_GAME = quiet.RUN_CARD_AT_ONCE + 10                                    # a pause at once


class FalseClock:
    """It ends: a session that waits for ever fails instead. The longest test needs about 23,000 s."""

    def __init__(self):
        self.time = 1000.0

    def now(self):
        return self.time

    def sleep(self, seconds):
        self.time += seconds
        if self.time > 1e5:
            raise AssertionError('the end of the false clock')


class FalseMachine:
    """Quiet but for `events`, a list of (from, to, readings), and for `keys`, times at which one was pressed."""

    def __init__(self, clock):
        self.clock, self.events, self.keys, self.last = clock, [], [], clock.now()
        self.facts = {'P3 gone': True, 'CP2K': False, 'card memory': IDLE_MEMORY}
        self.playing, self.reading, self.left = '', (2760, 10251, 95, 60), []
        self.known_to, self.card_failed, self.asked = {'card': self.last, 'containers': self.last}, None, self.last
        self.docker_since = self.last

    def look(self, container=False, alone=False):
        now = self.clock.now()
        pressed = max([t for t in self.keys if t <= now], default=-1e6)
        look = {'at': now, 'span_s': now - self.last, 'idle_s': now - pressed, 'cores': IDLE_CORES, 'card': IDLE_CARD,
                'card_pid': 7, 'containers': [], 'docker_silent_s': 0.0, 'driver_lost': None, 'logging_errors': 0,
                'clock': True, 'card_works': False, 'log': True, 'hap_paused': True, 'stop': None, 'missing': {}, 'by_name': {'a program': IDLE_CORES}}
        for start, end, readings in self.events:
            if start <= now < end:
                look.update(readings)
        # As the readings of `quiet.Machine`, which has tests of its own. Docker answers what it was asked at the look before
        if look['containers'] is not None:
            self.known_to['containers'], self.docker_since = self.asked, now
        elif 'docker_silent_s' not in [name for start, end, readings in self.events if start <= now < end for name in readings]:
            look['docker_silent_s'] = now - self.docker_since
        if look['span_s'] and look['card'] is not None:
            self.known_to['card'], self.card_failed = now, None
        elif look['span_s'] and self.card_failed is None:
            self.card_failed = now
        look['card_works'] = alone and look['card_works']       # beside a program of ours it says nothing
        look['card_silent_s'] = 0.0 if self.card_failed is None else now - self.card_failed
        look['known_to'], self.asked = dict(self.known_to), now
        if look['span_s']:      # otherwise it did not count the loads, and the next look has them
            self.last = now
        return look

    def start_facts(self):
        return dict(self.facts)

    def game(self):
        return self.playing

    def state(self):
        return self.reading

    def outlived(self):
        return self.left

    def name_of(self, pid):
        return 'a program'


class FalseProgram:
    def __init__(self, clock, launch, lasts, code=0, holds=True):
        self.clock, self.err, self.ends, self.code, self.holds = clock, launch['err'], clock.now() + lasts, code, holds

    def held(self):
        return self.holds

    def poll(self):
        return self.code if self.clock.now() >= self.ends else None

    def kill(self):
        raise AssertionError('a program was ended by force')

    terminate = send_signal = kill


class FalsePrograms:
    """`faults` maps the number of a start (from 0) to why its sample does not count, `ms` gives the time read and `ms_of`
    that of some programs, `left` says whether the frames of C left the tables. `reference` is the energy of every case,
    `prints` what some programs print for it instead of -1.0."""

    def __init__(self):
        self.faults, self.read_so_far, self.ms, self.left = {}, 0, lambda: SECRET_MS, False
        self.ms_of, self.reference, self.prints = {}, None, {}

    def prepare(self, program, case, amount):
        return {'command': [program, turn.name(case)], 'out': 'out', 'err': 'some.err', 'stdin': None,
                'mask': None if turn.is_deepmd(program) else turn.PROGRAM_MASK}

    def evaluate(self, program, *what):
        return self.prepare(program, dict(zip(('model', 'natoms', 'precision', 'tables'), what)), 0)

    def read(self, program, case, amount, ended):
        why = self.faults.get(self.read_so_far)
        self.read_so_far += 1
        return self.ms_of.get(program) or self.ms(), [why] if why else [], {
            'energy': self.prints.get(program, '-1.0'), 'trajectory': 'long.jsonl'}

    def dynamics(self, trajectory):
        return {'command': ['new', trajectory], 'out': 'out', 'err': 'some.err', 'stdin': None, 'mask': turn.PROGRAM_MASK}

    def left_tables(self, ended):
        return self.left

    def references(self, only):
        return [('se_e2_a', 192), ('hap', None)]

    def differences(self, model, natoms, ended):
        return {'energy_per_atom': 0.0, 'force_max': 0.0}

    def energy(self, case):
        return self.reference


class Bench:
    """A session of 192 atoms on false things. `starts` has the time and the command of everything started, `codes` the
    exit codes by program."""

    def __init__(self, folder, **options):
        self.folder, self.clock, self.starts, self.lasts = Path(folder), FalseClock(), [], 4.0
        self.machine, self.programs, self.manifest = FalseMachine(self.clock), FalsePrograms(), []
        self.codes, self.holds, self.said = {}, True, io.StringIO()
        self.session = turn.Session(self.machine, self.programs, turn.Lanes(self.folder, self.clock), self.unchanged,
                                    self.folder / 'record.json', self.folder, clock=self.clock, start=self.start,
                                    **{'only': (192,), **options})
        self.session.numbers = collections.defaultdict(lambda: 1)

    def unchanged(self):
        self.manifest.append(self.clock.now())

    def start(self, **launch):
        self.starts.append((self.clock.now(), *launch['command']))
        return FalseProgram(self.clock, launch, self.lasts, self.codes.get(launch['command'][0], 0), self.holds)

    def rounds(self, count=1, block='A'):
        return [(f'{block}{r}', functools.partial(self.session.round, block, r)) for r in range(1, count + 1)]

    def go(self, stages=None):
        with contextlib.redirect_stdout(self.said):
            return self.session.go(stages or self.rounds())

    def record(self):
        return json.loads((self.folder / 'record.json').read_text(encoding='utf-8'))

    def lanes(self):
        return sorted(lane for lane in turn.LANES if (self.folder / lane).exists())


def running(name):
    """In place of the list of processes: this one, with that name."""
    return unittest.mock.patch.object(quiet, 'processes', lambda: {os.getpid(): {'name': name}})


class SessionTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.folder = folder.name

    def bench(self, **options):
        return Bench(self.folder, **options)

    # A round of A at 192 atoms: 4 slots of 1 + 4 samples of 4 s. The first look is at 1000 s and the quiet minute ends at
    # 1060 s, so sample k (from 0) goes from 1060 + 4 k to 1064 + 4 k, with a look at its end and, being short, none within.
    DURING = 1100.0

    def test_the_driver_goes_without_an_end(self):
        """Read from the disk in the second round: what was timed in it does not count, and the rest is told as of a record
        with an end."""
        bench, disk = self.bench(), {}
        sample = bench.session.sample

        def one(*args, **options):
            if len(bench.session.samples) == 35:
                disk.update({name: json.loads((bench.folder / name).read_text(encoding='utf-8'))
                             for name in ('record.json', 'session.json')})
            return sample(*args, **options)
        bench.session.sample = one
        bench.go(bench.rounds(2))
        record, times = disk['record.json'], disk['session.json']
        self.assertNotIn('does_not_count', record)
        self.assertFalse(any('ms' in s for s in record['samples']))
        self.assertEqual((times['complete'], 'ended' in times, len(times['samples'])), (['A1'], False, 35))
        with running('Python.exe'), self.assertRaisesRegex(ValueError, f'its driver runs, process {os.getpid()}'):
            turn.closed(times)
        with running('explorer.exe'):       # the number was given again
            closed = turn.closed(times)
        self.assertEqual(closed['samples'][:20], times['samples'][:20])
        self.assertEqual(sum(s['counts'] for s in times['samples'][20:]), 12)
        self.assertEqual([s['why'] for s in closed['samples'][20:]],
                         [[] if s['head'] else ['its round was not finished'] for s in times['samples'][20:]])
        self.assertFalse(any(s['counts'] for s in closed['samples'][20:]))
        self.assertEqual(closed['summary']['se_e2_a 192 float64 nets']['new']['n'], 1)
        self.assertEqual(closed['does_not_count']['A'], '12 of 28 samples do not count')
        self.assertEqual(closed['ended_because'], 'the driver was gone, without an end')
        # What the driver last wrote may still say that the block counts
        starts, first = [f'run x.json {turn.SAMPLED}'], {**times, 'record': 'x.json', 'does_not_count': {'A': None}}
        with running('explorer.exe'):
            self.assertEqual(turn.blocks_again(first, starts), ('A',))
        # A session.json from before the end
        with self.assertRaisesRegex(ValueError, 'ended later; --again takes x.json'):
            turn.blocks_again(first, [*starts, 'run x.json ended: complete'])
        self.assertIs(turn.closed(ended := {'ended': 'x'}), ended)

    def test_a_round_that_was_complete_when_the_driver_went(self):
        """`complete` is on the disk before the next sample."""
        bench = self.bench()
        seen = []
        bench.go([*bench.rounds(), ('then', lambda: seen.append(json.loads(
            (bench.folder / 'session.json').read_text(encoding='utf-8'))['complete']))])
        self.assertEqual(seen, [['A1']])

    def test_the_tables_of_a_session_whose_driver_went(self):
        """The numbers of atoms are texts in the file."""
        samples = [{'block': 'C', 'round': i + 1, 'slot': slot, 'case': turn.name(case), 'head': False, 'ms': 1.0, 'counts': True,
                    'why': []} for slot in turn.SLOTS['C'] for case in turn.cases_of(slot, 'C') for i in range(5)]
        record = {'samples': samples, 'complete': [f'C{i}' for i in range(1, 6)], 'does_not_count': {'C': None},
                  'left_tables': {88: False, 169: False, 224: False}, 'pid': os.getpid()}
        with running('explorer.exe'):
            self.assertEqual(turn.closed(json.loads(json.dumps(record)))['does_not_count'], {'C': None})
            gone = turn.closed(json.loads(json.dumps({**record, 'left_tables': {}})))
        self.assertEqual(gone['does_not_count'], {'C': '6 of 12 cases are not measured'})

    def test_a_run_without_a_sample_shows_no_times(self):
        """The numbers of the pilot are 2 s or 5 s over a time."""
        bench = self.bench()

        def pilot():
            bench.session.numbers['deepmd se_e2_a 192 float64 nets'] = (20, 592)
            raise turn.End('the STOP file: a repair')
        self.assertFalse(bench.go([('pilot', pilot)]))
        record = bench.record()
        self.assertEqual(record['ended_because'], 'the STOP file: a repair')
        self.assertNotIn('592', json.dumps({**record, 'pid': None}))
        for hidden in ('numbers', 'summary', 'does_not_count'):
            self.assertNotIn(hidden, record)

    def test_a_quiet_round(self):
        bench = self.bench()
        self.assertTrue(bench.go())
        samples = bench.record()['samples']
        self.assertEqual([s['slot'] for s in samples],
                         [slot for slot in ('new', 'old', 'deepmd', 'new again') for _ in range(5)])
        self.assertEqual([s['head'] for s in samples], [True, False, False, False, False] * 4)
        self.assertTrue(all(s['counts'] != s['head'] for s in samples))
        self.assertGreaterEqual(bench.starts[0][0], 1000 + quiet.START_WINDOW_S)
        self.assertEqual(bench.lanes(), [])

    def test_the_user_goes_first(self):
        for what in ({'card': A_GAME}, {'containers': ['of-somebody']}, {'hap_paused': False}):
            with self.subTest(what), tempfile.TemporaryDirectory() as folder:
                bench = Bench(folder)
                until = self.DURING + 500
                bench.machine.events = [(self.DURING, until, what)]
                lanes = []
                look = bench.machine.look
                bench.machine.look = lambda *a, **k: (lanes.append((bench.clock.now(), bench.lanes())), look(*a, **k))[1]
                self.assertTrue(bench.go())
                record = bench.record()
                self.assertEqual(len(record['pauses']), 1)
                # The sample that ran ended by itself, and nothing starts while the other is there
                within = [t for t, *_ in bench.starts if self.DURING + 5 < t < until]
                self.assertEqual(within, [])
                self.assertTrue(all(not held for t, held in lanes if self.DURING + 15 < t < until))
                # The round is there once, from its beginning, and what was timed of it before does not count
                self.assertEqual(sum(s['counts'] for s in record['samples']), 16)
                broken = [s for s in record['samples'] if 'its round was broken off' in s['why']]
                self.assertTrue(broken and not any(s['counts'] for s in broken))
                # Also the heads (0 and 5) and the one that ran (9) are no part of what is counted against the block
                self.assertEqual([i for i, s in enumerate(record['samples']) if s.get('run_again')], list(range(10)))

    def test_the_card_above_its_limit(self):
        bench = self.bench()        # two looks in a row, each at the end of a sample
        bench.machine.events = [(self.DURING, self.DURING + 5, {'card': SOME_CARD})]
        self.assertTrue(bench.go())
        self.assertEqual([p['why'] for p in bench.record()['pauses']], ['another program on the card'])
        self.assertEqual(bench.record()['largest_of_others'], {'card': SOME_CARD, 'cores': IDLE_CORES})

    def test_a_cuda_program_that_is_alone_on_the_card(self):
        """The counters do not show it. Nothing starts beside it, at the start and after a pause, and the record says why."""
        bench = self.bench()
        bench.machine.events = [(1000.0, 1200.0, {'card_works': True}), (1300.0, 1304.0, {'card': A_GAME}),
                                (1300.0, 1500.0, {'card_works': True})]
        self.assertTrue(bench.go())
        record = bench.record()
        self.assertGreaterEqual(bench.starts[0][0], 1255.0)     # a quiet minute after it
        self.assertEqual([start for start, *_ in bench.starts if 1305.0 < start < 1555.0], [])
        self.assertEqual((len(record['pauses']), len(record['waits'])), (1, 2))
        for wait in record['waits']:
            self.assertIn('the card does CUDA work, and nothing of ours runs', wait['why'])

    def test_three_samples_lost_by_one_look_each_are_no_pause(self):
        bench = self.bench()
        # Samples of 12 s from 1060 s on, with looks after 5, 10 and 12 s: the first look of three samples
        bench.lasts = 12.0
        bench.machine.events = [(t - 1, t + 1, {'card': SOME_CARD}) for t in (1065.0, 1077.0, 1089.0)]
        self.assertTrue(bench.go())
        self.assertEqual(bench.record()['pauses'], [])
        self.assertEqual([i for i, s in enumerate(bench.record()['samples']) if s['why'] == [quiet.CARD]], [0, 1, 2])

    def test_a_key_ends_the_quiet_for_a_quarter_of_an_hour(self):
        bench = self.bench()
        bench.machine.keys = [self.DURING]
        self.assertTrue(bench.go())
        self.assertEqual([p['why'] for p in bench.record()['pauses']], ['key or mouse'])
        self.assertEqual([t for t, *_ in bench.starts if self.DURING + 5 < t < self.DURING + quiet.START_IDLE_S], [])

    def test_a_key_during_the_last_look_of_the_start(self):
        bench = self.bench()

        def game():
            if not bench.machine.keys:
                bench.machine.keys.append(bench.clock.now() + 0.5)
                bench.clock.sleep(1.0)
            return ''
        bench.machine.game = game
        self.assertTrue(bench.go())
        self.assertEqual([p['why'] for p in bench.record()['pauses']], ['key or mouse'])

    def lost_by_load(self, start, end, lost, why=quiet.LOAD, events=()):
        """A load from `start` to `end`, or `events`, must take the samples `lost`; those that are no heads are repeated."""
        bench = self.bench()
        bench.machine.events = events or [(start, end, {'cores': 2.0})]
        self.assertTrue(bench.go())
        record = bench.record()
        samples = record['samples']
        self.assertEqual(record['pauses'], [])
        self.assertEqual([i for i, s in enumerate(samples) if s['why']], lost)
        self.assertTrue(all(samples[i]['why'] == [why] for i in lost))
        self.assertEqual(sum(s['counts'] for s in samples), 16)
        self.assertEqual([(s['slot'], s['case']) for s in samples if s['repeat']],
                         [(samples[i]['slot'], samples[i]['case']) for i in lost if not samples[i]['head']])

    def test_every_sample_that_overlaps_a_load_is_lost(self):
        # The looks at 1100, 1104 and 1108 s see the load, each since the look before: 12 s from 1096 s on. That is the end
        # of sample 8, so 9, 10 (the head of a slot) and 11 are lost, of which only the last was running when 10 s were full
        self.lost_by_load(1100.0, 1111.0, [9, 10, 11])

    def test_a_load_that_is_found_after_the_last_sample(self):
        # Seen at 1136 and 1140 s, the end of the round: 8 s. One more look, at 1145 s, makes it 13 s from 1132 s on
        self.lost_by_load(1136.0, 1146.0, [18, 19])

    def test_a_short_load_takes_nothing(self):
        self.lost_by_load(1100.0, 1107.0, [])

    def test_one_look_at_other_work_on_the_card(self):
        self.lost_by_load(0, 0, [9], quiet.CARD, [(1099.0, 1101.0, {'card': SOME_CARD})])     # the end of sample 9

    def test_a_reading_that_fails_after_the_last_sample(self):
        # The look at the end of sample 19 came too early to count the loads, and the next one gets no answer for them
        self.lost_by_load(0, 0, [19], 'no answer: cores', [(1140.0, 1141.0, {'span_s': 0.0}), (1145.0, 1146.0, {'cores': None})])

    def test_the_programs_of_a_load_are_named(self):
        bench = self.bench()
        bench.machine.events = [(1100.0, 1111.0, {'cores': 2.0, 'by_name': {'a.exe': 0.2, 'b.exe': 1.0, 'c.exe': 0.5, 'd.exe': 0.3}})]
        self.assertTrue(bench.go())
        self.assertIn('most processors: b.exe 1.00, c.exe 0.50, d.exe 0.30\n', bench.said.getvalue())
        self.assertNotIn('b.exe', json.dumps(bench.record()))       # the names are for this machine

    # The samples that end at 1100 and at 1112 s: the last of the old build and the third of DeePMD-kit
    OPEN = (('old', 1100.0, 9), ('deepmd', 1112.0, 12))

    def test_an_open_look_that_is_settled_by_nothing(self):
        for what, (slot, at, k), looks in itertools.product(('card', 'containers'), self.OPEN, (1, 3)):
            with self.subTest((what, slot, looks)), tempfile.TemporaryDirectory() as folder:
                bench = Bench(folder)
                bench.machine.events = [(at, at + 4 * looks - 1, {what: None})]
                self.assertTrue(bench.go())
                record = bench.record()
                self.assertEqual(record['samples'][k]['slot'], slot)
                self.assertEqual((len(record['samples']), [s['why'] for s in record['samples'] if s['why']], record['pauses']),
                                 (20, [], []))
                self.assertEqual(record['looks_without_answer'], {'card': 0, 'containers': 0, what: looks})
                self.assertEqual(bench.said.getvalue().count(f'seen: no answer: {what};'), looks)
                self.assertEqual(bench.said.getvalue().count(f'answered again: {what}, nothing found'), 1)

    def test_an_open_look_that_is_settled_by_a_load_of_the_card(self):
        """The answer is about all the time since the last one: also the sample that ended before it came is lost."""
        for (slot, at, k), looks in itertools.product(self.OPEN, (1, 2)):
            with self.subTest((slot, looks)), tempfile.TemporaryDirectory() as folder:
                bench = Bench(folder)
                came = at + 4 * looks
                bench.machine.events = [(at, came - 1, {'card': None}), (came, came + 1, {'card': SOME_CARD})]
                self.assertTrue(bench.go())
                record, lost = bench.record(), list(range(k, k + looks + 1))
                self.assertEqual(record['samples'][k]['slot'], slot)
                self.assertEqual([i for i, s in enumerate(record['samples']) if s['why']], lost)
                self.assertTrue(all(record['samples'][i]['why'] == [quiet.CARD] for i in lost))
                self.assertEqual((record['pauses'], sum(s['counts'] for s in record['samples'])), ([], 16))     # repeated
                self.assertIn('answered again: card, with what was seen', bench.said.getvalue())

    def test_an_open_look_that_is_settled_beside_a_load(self):
        """The load took the samples since 1104 s, the card those since its last answer at 1096 s."""
        bench = self.bench()
        bench.machine.events = [(1100.0, 1115.0, {'card': None}), (1116.0, 1117.0, {'card': SOME_CARD}), (1108.0, 1117.0, {'cores': 2.0})]
        self.assertTrue(bench.go())
        record = bench.record()
        self.assertEqual({i: s['why'] for i, s in enumerate(record['samples']) if s['why']},
                         {9: [quiet.CARD], 10: [quiet.CARD], **{i: [quiet.LOAD, quiet.CARD] for i in (11, 12, 13)}})
        self.assertIn('answered again: card, with what was seen', bench.said.getvalue())
        self.assertEqual((record['pauses'], sum(s['counts'] for s in record['samples'])), ([], 16))

    def test_an_open_look_that_is_settled_by_somebody(self):
        """A container of somebody else, or a game: the user goes first, and the round is made again."""
        for (what, found, why), (slot, at, k) in itertools.product(
                (('containers', ['of-somebody'], quiet.CONTAINER), ('card', A_GAME, quiet.CARD_PAUSE)), self.OPEN):
            with self.subTest((what, slot)), tempfile.TemporaryDirectory() as folder:
                bench = Bench(folder)
                bench.machine.events = [(at, at + 3, {what: None}), (at + 4, at + 100, {what: found})]
                self.assertTrue(bench.go())
                record = bench.record()
                self.assertEqual([p['why'] for p in record['pauses']], [why])
                samples = record['samples']
                self.assertEqual(samples[k]['slot'], slot)
                # Docker's last answer was to a question from the beginning of the sample before
                self.assertEqual([i for i, s in enumerate(samples) if why in s['why']],
                                 [k - 1, k, k + 1] if what == 'containers' else [k, k + 1])
                self.assertFalse(any(s['counts'] for s in samples[:k + 2]))
                self.assertEqual((len(samples), sum(s['counts'] for s in samples[k + 2:])), (k + 2 + 20, 16))

    def test_the_end_of_a_round_waits_for_an_open_look(self):
        """The last sample ends at 1140 s and is one of omniMD; in a round of DeePMD-kit's slot alone it ends at 1080 s."""
        for slots, last in ((None, 1140.0), ((('deepmd', turn.cases_of('deepmd', 'A', (192,))),), 1080.0)):
            for what, found, lost in (('card', IDLE_CARD, False), ('containers', [], False), ('card', SOME_CARD, True),
                                      ('containers', ['of-somebody'], True)):
                with self.subTest((slots and 'deepmd', what, found)), tempfile.TemporaryDirectory() as folder:
                    bench, ended = Bench(folder), []
                    bench.machine.events = [(last, last + 6, {what: None}), (last + 10, last + 11, {what: found})]
                    plan = unittest.mock.patch.object(turn, 'round_plan', lambda *a: slots) if slots else contextlib.nullcontext()
                    with plan:
                        self.assertTrue(bench.go([*bench.rounds(), ('then', lambda: ended.append(bench.clock.now()))]))
                    record = bench.record()
                    n = 5 if slots else 20
                    self.assertEqual(record['samples'][n - 1]['slot'], 'deepmd' if slots else 'new again')
                    self.assertGreaterEqual(ended[0], last + 10)
                    self.assertEqual(sum(s['counts'] for s in record['samples']), 4 if slots else 16)
                    self.assertEqual(len(record['samples']) > n, lost)
                    self.assertEqual(record['samples'][n - 1]['counts'], not lost)
                    self.assertEqual(len(record['pauses']), what == 'containers' and lost)

    def test_sixty_seconds_without_an_answer(self):
        for slot, at, k in self.OPEN:
            with self.subTest(slot), tempfile.TemporaryDirectory() as folder:     # the card
                bench = Bench(folder)
                bench.machine.events = [(at, at + 100, {'card': None})]
                self.assertTrue(bench.go())
                record = bench.record()
                self.assertEqual([p['why'] for p in record['pauses']], [quiet.CARD_SILENT])
                self.assertNotIn('answered again', bench.said.getvalue())       # it did in the pause; those samples are gone
                samples = record['samples']
                self.assertEqual(samples[k]['slot'], slot)
                silent = [i for i, s in enumerate(samples) if quiet.CARD_SILENT in s['why']]
                self.assertEqual(silent[0], k)
                self.assertEqual(silent, list(range(k, silent[-1] + 1)))
                self.assertFalse(any(s['counts'] for s in samples[:silent[-1] + 1]))
                # The last look without an answer comes 5 s before the card is back, or less, and a quiet minute after it
                within = [t for t, *_ in bench.starts if at + 65 < t < at + 95 + quiet.START_WINDOW_S]
                self.assertEqual(within, [])
                self.assertEqual(sum(s['counts'] for s in samples), 16)
            with self.subTest((slot, 'Docker')), tempfile.TemporaryDirectory() as folder:
                bench = Bench(folder)
                bench.machine.events = [(at, 1e9, {'containers': None})]
                self.assertFalse(bench.go())
                record = bench.record()
                self.assertEqual((record['ended_because'], record['pauses']), ('Docker is silent', []))
                self.assertEqual(record['samples'][k]['slot'], slot)
                self.assertFalse(any(s['counts'] for s in record['samples']))
                self.assertTrue(at + 55 <= bench.clock.now() <= at + 65)

    def test_a_silent_card_at_the_end_of_a_round(self):
        bench = self.bench()
        bench.machine.events = [(1140.0, 1300.0, {'card': None})]
        self.assertTrue(bench.go())
        self.assertEqual([p['why'] for p in bench.record()['pauses']], [quiet.CARD_SILENT])
        self.assertEqual([len(bench.record()['samples']), sum(s['counts'] for s in bench.record()['samples'])], [40, 16])

    def test_the_cards_last_answer_within_a_sample_that_has_ended(self):
        """Samples of 12 s: the last answer at 1077 s lies in the second, which ends at 1084 s, the next comes at 1089 s."""
        bench = self.bench()
        bench.lasts = 12.0
        bench.machine.events = [(1081.0, 1085.0, {'card': None}), (1088.0, 1090.0, {'card': SOME_CARD})]
        self.assertTrue(bench.go())
        record = bench.record()
        self.assertEqual([i for i, s in enumerate(record['samples']) if s['why']], [1, 2])
        self.assertEqual((record['pauses'], sum(s['counts'] for s in record['samples'])), ([], 16))

    def test_open_looks_do_not_count_towards_three_in_a_row(self):
        bench = self.bench()
        bench.machine.events = [(self.DURING, self.DURING + 30, {'card': None})]
        self.assertTrue(bench.go())
        self.assertEqual((bench.record()['pauses'], len(bench.record()['samples'])), ([], 20))

    def test_a_good_sample_with_an_open_look_breaks_a_row(self):
        """Samples of 12 s with looks after 5, 10 and 12 s; a load takes the second, the third and the fifth."""
        for what in ('card', 'containers'):
            with self.subTest(what), tempfile.TemporaryDirectory() as folder:
                bench = Bench(folder)
                bench.lasts = 12.0
                bench.machine.events = [(1077.0, 1097.0, {'cores': 2.0}), (1100.0, 1102.0, {what: None}), (1113.0, 1121.0, {'cores': 2.0})]
                self.assertTrue(bench.go())
                record = bench.record()
                self.assertEqual([i for i, s in enumerate(record['samples']) if s['why']], [1, 2, 4])
                self.assertEqual((record['pauses'], record['looks_without_answer'][what]), ([], 1))

    def test_a_docker_that_is_always_slow_holds_nothing_up(self):
        """Each answer is to a question from before the last open look; what is no sample waits for those until its own end."""
        bench = self.bench()
        look, looks = bench.machine.look, []

        def slow(*args, **options):
            found = look(*args, **options)
            looks.append(found['at'])
            if found['at'] > self.DURING:       # the answer to the question of the look before last, and at every second look none
                found['containers'] = None if len(looks) % 2 else []
                found['known_to']['containers'] = looks[-4 if len(looks) % 2 else -3]
            return found
        bench.machine.look, bench.lasts = slow, 8.0
        self.assertTrue(bench.go([('agreement', bench.session.agreement), *bench.rounds()]))
        self.assertEqual(sum(s['counts'] for s in bench.record()['samples']), 16)
        self.assertLess(bench.clock.now(), 2000.0)

    def test_what_is_no_sample_waits_for_dockers_answer_to_its_last_open_look(self):
        """An evaluation of 12 s with open looks at 1065, 1070 and 1072 s. The answer at 1077 s is about 1066 s, the one at 1082 s
        about 1073 s, and only that one can say whether somebody was there at the end."""
        for found, again in (([], False), (['of-somebody'], True)):
            with self.subTest(found), tempfile.TemporaryDirectory() as folder:
                bench = Bench(folder)
                bench.lasts, look = 12.0, bench.machine.look

                def slow(*args, **options):
                    one = look(*args, **options)
                    if 1064.0 < one['at'] < 1074.0:
                        one['containers'], one['known_to']['containers'] = None, 1060.0
                    elif 1074.0 < one['at'] < 1079.0:
                        one['known_to']['containers'] = 1066.0
                    elif 1079.0 < one['at'] < 1084.0:
                        one['containers'], one['known_to']['containers'] = found, 1073.0
                    return one
                bench.machine.look = slow
                self.assertTrue(bench.go([('agreement', bench.session.agreement)]))
                self.assertEqual(bench.starts[0][0], 1060.0)
                self.assertGreaterEqual(bench.starts[1][0], 1082.0)
                self.assertEqual(bench.starts[0][1:] == bench.starts[1][1:], again)
                self.assertEqual([d['why'] for d in bench.record()['disturbed']], [[quiet.CONTAINER]] if again else [])

    def test_an_open_look_during_the_agreement(self):
        """What is no sample is settled before the next program starts; the first evaluation ends at 1064 s."""
        for found, again in ((IDLE_CARD, False), (SOME_CARD, True)):
            with self.subTest(found), tempfile.TemporaryDirectory() as folder:
                bench = Bench(folder)
                bench.machine.events = [(1064.0, 1068.0, {'card': None}), (1069.0, 1070.0, {'card': found})]
                self.assertTrue(bench.go([('agreement', bench.session.agreement)]))
                self.assertGreaterEqual(bench.starts[1][0], 1069.0)
                self.assertEqual(bench.starts[0][1:] == bench.starts[1][1:], again)
                self.assertEqual([d['why'] for d in bench.record()['disturbed']], [[quiet.CARD]] if again else [])

    def test_three_samples_in_a_row(self):
        bench = self.bench()
        bench.machine.events = [(self.DURING, self.DURING + 300, {'cores': 2.0})]
        self.assertTrue(bench.go())
        (pause,), samples = bench.record()['pauses'], bench.record()['samples']
        self.assertTrue(pause['why'].startswith('three samples in a row'))
        # 11, 12 and 13 end after 10 s of load; it began in 9
        self.assertEqual([i for i, s in enumerate(samples) if quiet.LOAD in s['why']], [9, 10, 11, 12, 13])

    def test_looks_between_the_samples_only(self):
        bench = self.bench(between=True)
        bench.lasts, looks, look = 12.0, [], bench.machine.look
        bench.machine.look = lambda *a, **k: (looks.append(bench.clock.now()), look(*a, **k))[1]
        self.assertTrue(bench.go())
        self.assertEqual([t for t in looks for start, *_ in bench.starts if start < t < start + bench.lasts], [])
        self.assertEqual(sum(s['counts'] for s in bench.record()['samples']), 16)
        self.assertEqual(bench.record()['samples'][1]['card']['readings'], 24)      # the clock is read all the same

    def test_the_third_pause_ends_the_session(self):
        bench = self.bench()
        bench.machine.events = [(self.DURING + k * 200, self.DURING + k * 200 + 20, {'card': A_GAME}) for k in range(9)]
        self.assertFalse(bench.go(bench.rounds(5)))
        self.assertEqual(len(bench.record()['pauses']), 3)
        self.assertIn('third pause', bench.record()['ended_because'])
        self.assertEqual(bench.lanes(), [])
        samples = bench.record()['samples']
        self.assertTrue(samples[0]['run_again'])
        self.assertNotIn('run_again', samples[-1])      # its round was not

    def test_the_stop_file_and_what_else_ends_a_session(self):
        for what, why in (({'stop': 'a repair'}, 'STOP file: a repair'), ({'stop': ''}, 'no reason'),
                          ({'driver_lost': 'gone'}, 'driver'), ({'docker_silent_s': 60.0}, 'Docker')):
            with self.subTest(why), tempfile.TemporaryDirectory() as folder:
                bench = Bench(folder)
                bench.machine.events = [(self.DURING, 1e9, what)]
                self.assertFalse(bench.go())
                self.assertIn(why, bench.record()['ended_because'])
                self.assertLess(bench.starts[-1][0], self.DURING + quiet.LOOK_S)
                self.assertFalse(any(s['counts'] for s in bench.record()['samples']))
                self.assertEqual(bench.lanes(), [])

    def test_a_driver_lost_while_waiting(self):
        for start, started in ((1000.0, False), (self.DURING + 30, True)):      # before the first start, and in a pause
            with self.subTest(start), tempfile.TemporaryDirectory() as folder:
                bench = Bench(folder)
                bench.machine.events = [(self.DURING, self.DURING + 20, {'card': A_GAME}), (start, 1e9, {'driver_lost': 'gone'})]
                self.assertFalse(bench.go())
                self.assertIn('driver', bench.record()['ended_because'])
                self.assertEqual(bool(bench.starts), started)

    def test_a_silent_docker_before_the_first_start_is_waited_for(self):
        bench = self.bench()
        bench.machine.events = [(1000.0, 1030.0, {'docker_silent_s': 60.0, 'containers': None})]
        self.assertTrue(bench.go())

    def test_six_hours_of_clock(self):
        bench = self.bench()
        bench.machine.events = [(self.DURING, 1e9, {'card': A_GAME})]
        self.assertFalse(bench.go())
        self.assertEqual(bench.record()['ended_because'], '6 h of clock')

    def test_a_machine_that_is_never_quiet(self):
        """Before its first start the driver waits without an end; here the clock has one."""
        bench = self.bench()
        bench.machine.facts['card memory'] = quiet.START_MEMORY_BYTES
        with self.assertRaisesRegex(AssertionError, 'the end of the false clock'):
            bench.go()
        self.assertEqual(bench.starts, [])

    def test_a_program_that_hangs_is_left_alone(self):
        bench = self.bench()
        bench.lasts = 1e12
        forbidden = unittest.mock.Mock(side_effect=AssertionError('a program was ended by force'))
        with unittest.mock.patch.object(subprocess, 'run', forbidden), unittest.mock.patch('os.kill', forbidden), \
                unittest.mock.patch.multiple(subprocess.Popen, kill=forbidden, terminate=forbidden, send_signal=forbidden):
            self.assertFalse(bench.go())
        self.assertIn('hangs', bench.record()['ended_because'])
        self.assertEqual(len(bench.starts), 1)
        self.assertEqual(len(bench.record()['samples']), 1)
        self.assertEqual(bench.lanes(), ['gpu-omnimd.1'])   # the program still has the card

    def test_a_program_that_is_not_held_to_its_cores(self):
        bench = self.bench()
        bench.holds = False
        self.assertFalse(bench.go())
        self.assertIn('not held', bench.record()['ended_because'])
        self.assertEqual(bench.lanes(), ['gpu-omnimd.1'])   # it runs on

    def test_a_container_that_outlives_its_client(self):
        for left, goes in (([], True), (['omnimd-timing-1-0011'], False), (None, False)):
            with self.subTest(left), tempfile.TemporaryDirectory() as folder:
                bench = Bench(folder)
                bench.codes, bench.machine.left = {'deepmd': 1}, left
                self.assertEqual(bench.go(), goes)
                self.assertEqual(bench.lanes(), [] if goes else ['gpu-omnimd.1'])
                if not goes:
                    self.assertIn('container', bench.record()['ended_because'])
                    self.assertEqual([program for _, program, _ in bench.starts].count('deepmd'), 1)

    def test_docker_that_cannot_even_be_asked(self):
        bench = self.bench()

        def broken():
            raise OSError('docker cannot be started')
        bench.codes, bench.machine.outlived = {'deepmd': 1}, broken
        with self.assertRaises(OSError):
            bench.go()
        self.assertEqual(bench.lanes(), ['gpu-omnimd.1'])   # the container may still use the card

    def test_a_lost_sample_is_repeated_once_at_the_end_of_its_round(self):
        bench = self.bench()
        bench.programs.faults = {k: 'the program failed' for k in (3, 7, 8, 21)}
        self.assertTrue(bench.go())
        samples = bench.record()['samples']
        # A head, 3 again, a head for the other program, 7 and 8 again
        self.assertEqual(len(samples), 20 + 5)
        self.assertEqual([s['head'] for s in samples[20:]], [True, False, True, False, False])
        self.assertEqual([s['repeat'] for s in samples], [False] * 21 + [True, False, True, True])
        self.assertEqual([(s['slot'], s['case']) for s in samples[20:]],
                         [(samples[i]['slot'], samples[i]['case']) for i in (3, 3, 7, 7, 8)])
        self.assertEqual([samples[i]['counts'] for i in (21, 23, 24)], [False, True, True])     # no third for the first
        self.assertEqual(samples[3]['why'], ['the program failed'])

    def test_a_cold_or_a_slow_card(self):
        for reading, slots in (((2700, 10251, 95, 80), {'new', 'old', 'deepmd', 'new again'}),
                               ((2699, 10251, 95, 60), {'deepmd'}),     # its clock is no reason
                               ((2760, 10501, 95, 60), {'deepmd'}),     # the memory of an idle desktop
                               ((2760, 10251, 95, 81), set()), (None, set())):
            with self.subTest(reading), tempfile.TemporaryDirectory() as folder:
                bench = Bench(folder)
                bench.machine.reading = reading
                bench.go()
                samples = bench.record()['samples']
                self.assertEqual({s['slot'] for s in samples if s['counts']}, slots)
                if reading and reading[1] == 10251:
                    self.assertTrue(all(s['card']['mhz_median'] == reading[0] for s in samples))    # but written down

    def test_a_changed_file_ends_the_session(self):
        bench = self.bench()

        def unchanged():
            bench.manifest.append(0)
            if len(bench.manifest) == 2:
                raise turn.End('not what the manifest names: hap native')
        bench.session.unchanged = unchanged
        self.assertFalse(bench.go(bench.rounds(5)))
        record = bench.record()
        self.assertEqual((record['complete'], record['ended_because']), (['A1'], 'not what the manifest names: hap native'))
        self.assertEqual(sum(s['counts'] for s in record['samples']), 16)       # what is complete stays

    def test_a_dry_run_shows_no_times(self):
        bench = self.bench(hidden=True)
        bench.programs.faults = {36: 'the program failed'}      # 33 runs of the pilot come first
        stages = [(n, f) for n, f in turn.stages(bench.session, 'dry') if n in ('agreement', 'pilot', 'A1')]
        self.assertTrue(bench.go(stages))
        said, record = bench.said.getvalue(), (bench.folder / 'record.json').read_text(encoding='utf-8')
        self.assertIn(': valid', said)
        self.assertIn(': not valid: the program failed', said)
        for text in (said, record):
            self.assertNotIn('7.65', text)
            self.assertNotRegex(text, r'\d\d:\d\d')     # nor the time of day, from which it could be told
        for word in ('"ms"', '"amount"', '"numbers"', '"summary"', '"said"', '"span"', 'ms_per_eval'):
            self.assertNotIn(word, record)

    def test_the_times_are_hidden_until_the_session_has_ended(self):
        bench, seen = self.bench(), []

        def start(**launch):
            if bench.starts:
                seen.append((bench.folder / 'record.json').read_text(encoding='utf-8'))
            return bench.start(**launch)
        bench.session.start = start
        self.assertTrue(bench.go())
        self.assertIn('"counts": true', seen[-1])
        for text in (*seen, bench.said.getvalue()):
            self.assertNotIn('7.65', text)
            self.assertNotRegex(text, r'\d\d:\d\d')
        for file in ('record.json', 'session.json'):
            record = json.loads((bench.folder / file).read_text(encoding='utf-8'))
            self.assertEqual(record['samples'][-1]['ms'], SECRET_MS)
            self.assertIn('summary', record)

    def test_the_trial_shows_ratios_only(self):
        for between in (False, True):
            for watched, said in ((1.0, 'as the manifest says'), (1.02, 'ask the lead' if between else '--between')):
                with self.subTest((between, watched)), tempfile.TemporaryDirectory() as folder:
                    bench = Bench(folder, hidden=True, between=between)
                    bench.lasts = 10.0
                    bench.programs.ms = lambda: SECRET_MS * (watched if bench.session.clocked else 1.0)
                    looks, look = [], bench.machine.look
                    bench.machine.look = lambda *a, **k: (looks.append(bench.clock.now()), look(*a, **k))[1]
                    self.assertTrue(bench.go([('trial', bench.session.trial)]))
                    costs = bench.record()['watcher_costs']
                    self.assertEqual(list(costs), ['new', 'deepmd'])
                    self.assertTrue(all(abs(found['cost'] - (watched - 1)) < 1e-9 for found in costs.values()))
                    self.assertTrue(all(found['error'] < 1e-9 for found in costs.values()))
                    self.assertIn(said, bench.said.getvalue())
                    # A head and ten pairs for each program; in half of the pairs the clock is not read, and with looks
                    # between the samples there is none within any of them
                    samples = bench.session.samples
                    self.assertEqual([s['card'] is None for s in samples].count(True), 2 * turn.TRIAL_PAIRS)
                    self.assertEqual(len(samples), 2 * (1 + 2 * turn.TRIAL_PAIRS))
                    within = [t for t in looks for start, *_ in bench.starts if start < t < start + bench.lasts]
                    self.assertEqual(bool(within), not between)
                    self.assertEqual(samples[-1]['amount'][0], turn.UNTIMED_STEPS)
                    self.assertNotIn('7.65', bench.said.getvalue() + json.dumps(bench.record()))

    def test_a_trial_that_decides_nothing(self):
        """Half of the pairs at 0.96 and half at 1.04: no cost, but twice its error is 3.3 % with 10 pairs, 2.3 % with 20."""
        for pairs, then in ((turn.TRIAL_PAIRS, 'once more with --pairs 20'), (turn.TRIAL_MORE_PAIRS, 'ask the lead')):
            with self.subTest(pairs), tempfile.TemporaryDirectory() as folder:
                bench = Bench(folder, hidden=True, pairs=pairs)
                values = itertools.cycle((0.96, 1.04))
                bench.programs.ms = lambda: next(values) if bench.session.clocked else 1.0
                self.assertTrue(bench.go([('trial', bench.session.trial)]))
                self.assertEqual(len(bench.session.samples), 2 * (1 + 2 * pairs))
                for found in bench.record()['watcher_costs'].values():
                    self.assertAlmostEqual(found['cost'], 0.0)
                    self.assertAlmostEqual(found['error'], 1.25 * 0.04 / math.sqrt(pairs - 1))
                    self.assertEqual(found['pairs'], pairs)
                self.assertIn(f'it decides nothing, {"the trial " if pairs == 10 else ""}{then}', bench.said.getvalue())

    def test_a_start_says_once_that_it_got_as_far_as_samples(self):
        said = []
        bench = self.bench(sampled=lambda: said.append(len(bench.starts)))
        bench.machine.events = [(self.DURING, self.DURING + 20, {'card': A_GAME})]
        self.assertTrue(bench.go())
        self.assertEqual((len(bench.record()['pauses']), said), (1, [0]))       # before the first, and not again after a pause
        with tempfile.TemporaryDirectory() as folder:
            other = Bench(folder, sampled=lambda: said.append('no sample'))
            other.programs.differences = lambda *a: {'energy_per_atom': 1.0, 'force_max': 0.0}
            self.assertFalse(other.go(turn.stages(other.session, 'run')))
        self.assertEqual(said, [0])

    def test_the_steps_of_c(self):
        """omniMD's are fixed, those of DeePMD-kit's rows come each from its own pilot: 30 s, but at least 1,000."""
        bench = self.bench(blocks=('C',), only=(88,))
        bench.programs.ms_of = {'deepmd skin 0': 20.0, 'deepmd skin 2': 31.0}
        self.assertTrue(bench.go([('agreement', bench.session.agreement)]))
        case = turn.grid('C', 'hap', (88,), (turn.F64,), (False,))[0]
        self.assertEqual([bench.session.amount(program, case) for program in ('deepmd skin 0', 'deepmd skin 2', 'new')],
                         [(500, 1500), (500, 1000), 11000])

    def test_the_energy_of_each_row_of_c(self):
        for wrong in turn.SKINS:
            with self.subTest(wrong), tempfile.TemporaryDirectory() as folder:
                bench = Bench(folder, blocks=('C',), only=(88,))
                bench.programs.reference, bench.programs.prints = -1.0, {wrong: '-1.7'}
                self.assertFalse(bench.go(turn.stages(bench.session, 'run')))
                self.assertEqual(bench.record()['ended_because'], f'agreement missed: {wrong} hap 88 float64 nets')
                self.assertEqual(bench.record()['samples'], [])

    def test_two_rounds_of_c(self):
        """Both rows of DeePMD-kit have a slot with a head, and a lost sample is repeated in its own row."""
        bench = self.bench(only=(88,))
        bench.programs.faults = {8: 'the program failed'}
        self.assertTrue(bench.go(bench.rounds(2, 'C')))
        samples = bench.record()['samples']
        self.assertEqual([s['slot'] for s in samples], [slot for slot, count in (
            ('new', 5), ('deepmd skin 0', 2), ('deepmd skin 2', 2), ('new again', 5), ('deepmd skin 2', 2),     # repeated
            ('new again', 5), ('deepmd skin 2', 2), ('deepmd skin 0', 2), ('new', 5)) for _ in range(count)])
        self.assertEqual([s['head'] for s in samples[5:9] + samples[14:16]], [True, False] * 3)
        self.assertEqual([i for i, s in enumerate(samples) if s['repeat']], [15])
        self.assertEqual((samples[8]['counts'], samples[15]['counts']), (False, True))
        self.assertEqual({program for _, program, _ in bench.starts}, {'new', *turn.SKINS})

    def test_both_rows_of_c_are_deepmd_kits(self):
        """The clock of the card is no reason against them, and a container left behind by one ends the session."""
        bench = self.bench(only=(88,))
        bench.machine.reading = (2699, 10251, 95, 60)
        self.assertTrue(bench.go(bench.rounds(block='C')))
        self.assertEqual({s['slot'] for s in bench.record()['samples'] if s['counts']}, set(turn.SKINS))
        for row in turn.SKINS:
            with self.subTest(row), tempfile.TemporaryDirectory() as folder:
                bench = Bench(folder, only=(88,))
                bench.codes, bench.machine.left = {row: 1}, ['omnimd-timing-1-0011']
                self.assertFalse(bench.go(bench.rounds(block='C')))
                self.assertIn('container', bench.record()['ended_because'])
            with self.subTest(f'pilot of {row}'), tempfile.TemporaryDirectory() as folder:
                bench = Bench(folder, blocks=('C',), only=(88,))
                bench.codes, bench.machine.left = {row: 1}, ['omnimd-timing-1-0001']
                self.assertFalse(bench.go([('agreement', bench.session.agreement)]))
                self.assertIn('container', bench.record()['ended_because'])
                self.assertEqual(bench.record()['samples'], [])

    def test_the_tables_in_the_dynamics(self):
        for left in (False, True):
            with self.subTest(left), tempfile.TemporaryDirectory() as folder:
                bench = Bench(folder, only=(88,))
                bench.programs.left = left
                self.assertTrue(bench.go([*bench.rounds(block='C'), ('the tables of C', bench.session.tables)]))
                self.assertEqual(bench.record()['left_tables'], {'88': left})
                self.assertEqual([start[1:] for start in bench.starts].count(('new', 'long.jsonl')), 1)
                self.assertEqual(bench.session.good(), not left)

    def test_one_block_run_again(self):
        bench = self.bench(blocks=('B',))
        self.assertTrue(bench.go(turn.stages(bench.session, 'run')))
        self.assertEqual({what.split()[0] for _, _, what in bench.starts}, {'se_e3', 'hybrid', 'hybrid_e3'})
        record = bench.record()
        self.assertEqual({item['block'] for item in record['summary'].values()}, {'B'})
        self.assertEqual(record['does_not_count'], {'B': None})

    def test_block_c_run_again(self):
        """With a pilot and five rounds of both rows."""
        bench = self.bench(blocks=('C',), only=(88,))
        bench.session.numbers = {}      # not the false ones
        self.assertTrue(bench.go(turn.stages(bench.session, 'run')))
        record = bench.record()
        self.assertEqual(list(record['numbers']), [f'{row} hap 88 float64 nets' for row in turn.SKINS])
        self.assertEqual([record['summary']['hap 88 float64 nets'][row]['n'] for row in turn.SKINS], [5, 5])
        self.assertEqual(record['does_not_count'], {'C': None})

    def test_a_miss_of_the_agreement_ends_the_unit(self):
        bench = self.bench()
        bench.programs.differences = lambda *a: {'energy_per_atom': 0.0, 'force_max': 1.1e-14}
        self.assertFalse(bench.go(turn.stages(bench.session, 'run')))
        self.assertIn('agreement missed', bench.record()['ended_because'])
        self.assertEqual(bench.record()['samples'], [])

    def test_a_disturbed_agreement_leaves_a_trace(self):
        bench = self.bench()
        bench.machine.events = [(1062.0, 1066.0, {'cores': None})]      # the first evaluation ends at 1064 s
        self.assertTrue(bench.go([('agreement', bench.session.agreement)]))
        (disturbed,) = bench.record()['disturbed']
        self.assertEqual((disturbed['what'], disturbed['why']),
                         ('agreement of new se_e2_a 192 float64 nets', ['no answer: cores']))
        self.assertEqual(bench.starts[0][1:], bench.starts[1][1:])      # it ran again

    def test_a_lane_that_cannot_be_given_back_at_once(self):
        lanes = turn.Lanes(Path(self.folder), FalseClock())
        self.assertIsNone(lanes.take())
        rmdir, failures = Path.rmdir, [OSError('in use')] * 3

        def slow(path):
            if failures:
                raise failures.pop()
            rmdir(path)
        with unittest.mock.patch.object(Path, 'rmdir', slow):
            self.assertEqual((lanes.give_back(), lanes.held), ([], []))
        self.assertEqual(list(Path(self.folder).iterdir()), [])
        # One that fails to the end is still ours, not another's, and is given back later
        self.assertIsNone(lanes.take())
        with unittest.mock.patch.object(Path, 'rmdir', side_effect=OSError('in use')):
            self.assertEqual(lanes.give_back(), list(turn.LANES))
        self.assertIsNone(lanes.taken())
        self.assertIsNone(lanes.take())
        self.assertEqual((lanes.give_back(), list(Path(self.folder).iterdir())), ([], []))

    def test_a_lane_left_behind_is_in_the_record(self):
        bench = self.bench()
        bench.session.lanes.give_back = lambda but_the_card=False: ['build.1']
        self.assertTrue(bench.go())
        self.assertIn('build.1', bench.record()['ended_because'])

    def test_lanes_are_taken_all_or_none(self):
        lanes = turn.Lanes(Path(self.folder))
        (Path(self.folder) / 'build.2').mkdir()
        self.assertIn('build.2', lanes.taken())
        self.assertIn('build.2', lanes.take())
        self.assertFalse((Path(self.folder) / 'gpu-omnimd.1').exists())
        self.assertTrue((Path(self.folder) / 'build.2').exists())


class DecisionTests(unittest.TestCase):
    LOOK = {'at': 2000.0, 'span_s': 5.0, 'idle_s': 5000.0, 'cores': IDLE_CORES, 'card': IDLE_CARD, 'containers': [],
            'clock': True, 'card_works': False, 'log': True, 'docker_silent_s': 0.0, 'card_silent_s': 0.0, 'driver_lost': None, 'hap_paused': True,
            'stop': None}
    FACTS = {'P3 gone': True, 'CP2K': False, 'card memory': IDLE_MEMORY, 'game': ''}

    def looks(self, count=12, **last):
        return [dict(self.LOOK, at=2000.0 - 5 * (count - 1 - i)) for i in range(count - 1)] + [dict(self.LOOK, **last)]

    def test_all_starting_conditions(self):
        self.assertIsNone(quiet.may_start(self.FACTS, self.looks()))
        for name, value in (('P3 gone', False), ('CP2K', True), ('card memory', quiet.START_MEMORY_BYTES),
                            ('game', 'x (1): 40%')):
            self.assertIsNotNone(quiet.may_start({**self.FACTS, name: value}, self.looks()), name)
        for name, value in (('containers', ['x']), ('idle_s', 899.0), ('cores', quiet.START_CORES),
                            ('card', quiet.START_CARD_PERCENT), ('card_works', True), ('hap_paused', False)):
            self.assertIsNotNone(quiet.may_start(self.FACTS, self.looks(**{name: value})), name)
        self.assertIsNotNone(quiet.may_start(self.FACTS, self.looks(11)))       # 55 s

    def test_no_answer_is_never_quiet(self):
        for name in self.FACTS:
            self.assertEqual(quiet.may_start({**self.FACTS, name: None}, self.looks()), f'no answer: {name}')
        for name in ('idle_s', 'cores', 'card', 'containers', 'clock', 'log'):
            self.assertEqual(quiet.may_start(self.FACTS, self.looks(**{name: None})), f'no answer: {name}')
            action, why = quiet.verdict(self.looks(**{name: None}), 1000.0)
            self.assertEqual(action, quiet.UNKNOWN if name in ('card', 'containers') else quiet.SPOILT)
            self.assertIn('no answer', why)
        # A gap within the minute is no quiet minute either
        for name in ('cores', 'card', 'card_works'):
            looks = self.looks()
            looks[5][name] = None
            self.assertIsNotNone(quiet.may_start(self.FACTS, looks), name)
        for said in ('', 'samples 0', 'samples', 'game (12): 80%'):
            with self.assertRaises(quiet.NoAnswer):
                quiet.game(said)
        self.assertEqual(quiet.game('samples 311\n'), '')
        self.assertEqual(quiet.game('game (12): 80%\r\nsamples 311\r\n'), 'game (12): 80%')

    def test_ten_seconds_above_one_and_a_half_cores(self):
        looks = self.looks(cores=3.0)
        self.assertEqual(quiet.verdict(looks, 0.0)[0], quiet.GO)
        looks[-2]['cores'] = 1.6
        self.assertEqual(quiet.verdict(looks, 0.0)[0], quiet.SPOILT)
        looks[-2]['cores'] = 1.5
        self.assertEqual(quiet.verdict(looks, 0.0)[0], quiet.GO)
        self.assertIn(f'{quiet.LOAD_CORES} cores for {quiet.LOAD_S:.0f} s', quiet.LOAD)
        # The desktop's own programs, about one processor on 2026-12-30, keep nothing from starting and spoil nothing
        own = [dict(look, cores=1.1) for look in self.looks()]
        self.assertIsNone(quiet.may_start(self.FACTS, own))
        self.assertEqual(quiet.verdict(own, 0.0)[0], quiet.GO)
        self.assertLessEqual(quiet.START_CORES, quiet.LOAD_CORES)

    def test_other_programs_on_the_card(self):
        r, once = quiet.RUN_CARD_PERCENT, quiet.RUN_CARD_AT_ONCE
        self.assertTrue(5 <= r <= 15 and once == 30, (r, once))     # the rule lets the freeze set R so
        for before, now, action in ((IDLE_CARD, r, quiet.GO), (IDLE_CARD, r + 0.1, quiet.SPOILT), (r, once, quiet.SPOILT),
                                    (r + 0.1, r + 0.1, quiet.PAUSE), (IDLE_CARD, once + 0.1, quiet.PAUSE),
                                    (SOME_CARD, IDLE_CARD, quiet.GO)):
            looks = self.looks(card=now)
            looks[-2]['card'] = before
            self.assertEqual(quiet.verdict(looks, 0.0)[0], action, (before, now))
        # A look that repeats the loads of the one before is no second look
        looks = [*self.looks(card=SOME_CARD), dict(self.LOOK, at=2000.3, span_s=0.0, card=SOME_CARD)]
        self.assertEqual(quiet.verdict(looks, 0.0), (quiet.SPOILT, quiet.CARD))

    def test_a_look_without_the_cards_answer(self):
        # It is no quiet look between two loads, and what the look before saw is not said again
        looks = self.looks(card=SOME_CARD)
        looks[-2]['card'], looks[-3]['card'] = None, SOME_CARD
        self.assertEqual(quiet.verdict(looks, 0.0), (quiet.PAUSE, quiet.CARD_PAUSE))
        looks = self.looks(card=None)
        looks[-2]['card'] = SOME_CARD
        self.assertEqual(quiet.verdict(looks, 0.0), (quiet.UNKNOWN, 'no answer: card'))
        self.assertEqual(quiet.verdict(self.looks(card=None, containers=None), 0.0), (quiet.UNKNOWN, 'no answer: card, containers'))
        for silent, found in ((59.9, (quiet.UNKNOWN, 'no answer: card')), (60.0, (quiet.PAUSE, quiet.CARD_SILENT))):
            self.assertEqual(quiet.verdict(self.looks(card=None, card_silent_s=silent), 0.0), found)
        # A failed reading of the processors takes the sample, also beside one of the card
        self.assertEqual(quiet.verdict(self.looks(card=None, cores=None), 0.0), (quiet.SPOILT, 'no answer: cores'))

    def test_the_share_of_an_engine_from_two_raw_readings(self):
        before = {'pid_7_luid_1_eng_0': (100, 1000), 'pid_8_luid_1_eng_0': (50, 1000), 'pid_9_luid_1_eng_0': (5, 1000), 'x': (0, 0)}
        now = {'pid_7_luid_1_eng_0': (350, 2000), 'pid_8_luid_1_eng_0': (40, 2000), 'pid_10_luid_1_eng_0': (900, 2000), 'x': (9, 9)}
        self.assertEqual(quiet.shares(before, now), {(7, 'luid_1_eng_0'): 25.0, (8, 'luid_1_eng_0'): 4.0,
                                                     (10, 'luid_1_eng_0'): 90.0})       # 10 began after the first, 8 again
        self.assertEqual(quiet.shares({}, now), {})
        self.assertEqual(quiet.shares(now, now), {})

    def test_the_raw_counters_as_pdh_gives_them(self):
        """PDH_RAW_COUNTER_ITEM_W in 64 bit: the name, then PDH_RAW_COUNTER with its first and second value."""
        item = quiet.EngineLoad.Item
        self.assertEqual((ctypes.sizeof(item), item.name.offset, item.status.offset, item.ran.offset, item.clock.offset),
                         (48, 0, 8, 24, 32))
        given = (item * 3)(item('pid_7_a', 0, 0, 0, 5, 1000, 0), item('pid_7_b', 0xC0000BBA, 0, 0, 6, 1000, 0), item('pid_8_a', 1, 0, 0, 7, 1000, 0))

        def ask(name, *args, allowed=()):
            if name == 'PdhGetRawCounterArrayW':
                counter, size, count, buffer = args
                size._obj.value, count._obj.value = ctypes.sizeof(given), 3
                if buffer is not None:
                    ctypes.memmove(buffer, given, ctypes.sizeof(given))
        engines = quiet.EngineLoad.__new__(quiet.EngineLoad)
        engines.ask, engines.query, engines.counter = ask, None, None
        self.assertEqual(engines.raw(), {'pid_7_a': (5, 1000), 'pid_8_a': (7, 1000)})

    def test_an_empty_first_array_of_the_counters(self):
        """The next one is then the first: otherwise no later one would ever give a share."""
        engines = quiet.EngineLoad.__new__(quiet.EngineLoad)
        engines.before, readings = {}, [{}, {'pid_7_a': (5, 1000)}, {'pid_7_a': (105, 2000)}]
        engines.raw = lambda: readings.pop(0)
        for _ in range(2):
            self.assertRaises(quiet.NoAnswer, engines.read)
        self.assertEqual(engines.read(), {(7, 'a'): 10.0})

    def test_the_counters_after_a_reading_that_failed(self):
        """The next one is then about all the time since the last that was answered."""
        def reading(ran, clock):
            return {'pid_7_x': (ran, clock)}
        engines = quiet.EngineLoad.__new__(quiet.EngineLoad)
        engines.before = reading(0, 0)
        engines.raw = unittest.mock.Mock(side_effect=[reading(100, 1000), quiet.NoAnswer('0x1'), {}, reading(1000, 4000), reading(1000, 5000)])
        self.assertEqual(engines.read(), {(7, 'x'): 10.0})
        for _ in range(2):
            with self.assertRaises(quiet.NoAnswer):
                engines.read()
        self.assertEqual(engines.read(), {(7, 'x'): 30.0})
        self.assertEqual(engines.read(), {(7, 'x'): 0.0})

    def test_who_took_most_in_a_load(self):
        looks = self.looks(3)
        for look, cores, by_name in zip(looks, (1.0, 2.0, 3.0), ({'c': 9.0}, {'a': 2.0}, {'a': 1.0, 'b': 2.0})):
            look.update(cores=cores, by_name=by_name)
        self.assertEqual(quiet.loaded_by(looks), [('a', 1.5), ('b', 1.0)])
        self.assertEqual(quiet.loaded_by(self.looks()), [])

    def test_the_entries_of_the_driver(self):
        """As wevtutil gives them: one after the other, without a root."""
        def entry(provider, number, text):
            return (f"<Event xmlns='http://schemas.microsoft.com/win/2004/08/events/event'><System><Provider Name='{provider}'/>"
                    f"<EventID Qualifiers='49322'>{number}</EventID></System><EventData><Data>\\Device\\Video3</Data>"
                    f"<Data>{text}</Data></EventData></Event>\r\n")
        harmless = entry('nvlddmkm', 13, 'Graphics FECS Exception: Logging error 0x2')
        reset, back = entry('nvlddmkm', 153, 'Resetting TDR occurred'), entry('Display', 4101, 'nvlddmkm')
        warp = entry('nvlddmkm', 13, 'Graphics SM Warp Exception on (GPC 0, TPC 0, SM 0): Out Of Range Address')
        for said, found in (('', (0, 0)), (harmless, (0, 1)), (harmless * 2, (0, 2)), (harmless + reset, (1, 1)),
                            (warp + harmless, (1, 1)), (back, (1, 0)), ('Event[0]: nvlddmkm', (0, 0))):
            self.assertEqual(quiet.driver_entries(said), found, said)

    def test_a_question_without_an_answer(self):
        clock, programs = FalseClock(), []

        def start(command, out, err):
            programs.append(FalseProgram(clock, {'err': err, 'mask': None}, 1e9))
            return programs[-1]
        question = quiet.Question(['docker', 'ps'], 'docker-ps', clock, start)
        self.assertEqual(question.turn(), (None, 0.0))
        clock.sleep(61)
        answer, silent = question.turn()
        self.assertIsNone(answer)
        self.assertGreaterEqual(silent, quiet.SILENT_S)
        with self.assertRaises(quiet.NoAnswer):
            question.now(patience_s=5)
        self.assertEqual(len(programs), 1)      # not asked again beside itself

    def test_the_answer_of_a_question(self):
        clock = FalseClock()
        with tempfile.TemporaryDirectory() as folder:
            def start(command, out, err):
                Path(out).write_text('name\n')
                program = FalseProgram(clock, {'err': err, 'mask': None}, 0.1)
                program.out, program.poll = out, lambda: None if clock.now() < program.ends else code
                return program
            for code, answer in ((0, 'name\n'), (1, None)):
                question, asked = quiet.Question(['x'], f'{folder}/x', clock, start), clock.now()
                question.turn()
                clock.sleep(5)
                found, silent = question.turn()
                self.assertEqual((found, silent), (answer, 0.0 if code == 0 else 5.0))
                self.assertEqual(question.answered, asked if code == 0 else None)

    def test_whose_program_it_is(self):
        def process(parent, created, cpu_s, name='x'):
            return {'parent': parent, 'created': created, 'cpu_s': cpu_s, 'name': name}
        before = {0: process(0, 0, 500.0), 10: process(1, 5, 1.0), 20: process(1, 5, 1.0), 40: process(1, 1, 9.0, 'vmmemWSL')}
        now = {0: process(0, 0, 505.0), 10: process(1, 5, 2.0), 11: process(10, 6, 8.0), 12: process(11, 7, 3.0),
               13: process(10, 2, 4.0), 20: process(1, 9, 2.5), 40: process(1, 1, 19.0, 'vmmemWSL')}
        ours = quiet.family(now, 10)
        self.assertEqual(ours, {10, 11, 12})        # 13 is older than its parent: that id was another's
        self.assertEqual(quiet.family(now, 10, with_docker=True), {10, 11, 12, 40})
        names = {41: 'com.docker.backend.exe', 42: 'Docker Desktop.exe', 43: 'com.docker.build.exe', 44: 'vmwp.exe', 45: 'docker.exe',
                 46: 'dockerless.exe'}
        named = {**now, **{pid: process(1, 1, 0.0, name) for pid, name in names.items()}}
        self.assertEqual(quiet.family(named, 10), {10, 11, 12})
        self.assertEqual(quiet.family(named, 10, with_docker=True), {10, 11, 12, 40, 41, 42, 43, 44})
        self.assertAlmostEqual(quiet.cores_of_others(before, now, ours, 5.0), (4.0 + 2.5 + 10.0) / 5)
        load = {(11, '3D'): 90.0, (20, '3D'): 4.0, (13, '3D'): 3.0, (20, 'copy'): 5.0, (99, '3D'): 50.0}
        self.assertEqual(quiet.card_of_others(load, now, ours), (7.0, 20))
        self.assertEqual(quiet.card_of_others({}, now, ours), (0.0, None))
        # What Windows copies beside a program of ours; its other engines, and the copying of anybody else, stay
        now[4] = process(0, 1, 0.0, 'System')
        copy, other = 'luid_0x0_0x1_phys_0_eng_3_engtype_Copy', 'luid_0x0_0x1_phys_0_eng_0_engtype_3D'
        for load, beside, found in (({(4, copy): 60.0}, True, (0.0, None)), ({(4, copy): 60.0}, False, (60.0, 4)),
                                    ({(4, other): 60.0}, True, (60.0, 4)), ({(20, copy): 60.0}, True, (60.0, 20)),
                                    ({(4, copy): 60.0, (20, copy): 7.0}, True, (7.0, 20)),
                                    ({(4, copy): 60.0, (4, other): 3.0}, True, (3.0, 4))):
            self.assertEqual(quiet.card_of_others(load, now, ours, beside), found)

    def test_the_clock_counts_only_while_the_card_works(self):
        # Readings of 2026-11-22: the idle desktop, omniMD's first sample of a slot (192 atoms, float64), and DeePMD-kit at
        # 192 atoms in float32, which slows the card down by itself
        idle = [(1110, 810, 30, 37), (435, 5001, 13, 41), (2775, 10501, 27, 45)]
        omnimd = [(2520, 10251, 97, 44), (2775, 10251, 98, 49), (2775, 10251, 97, 50), (2775, 10251, 97, 50)]
        deepmd = [(2520, 10251, 36, 45)] * 10 + [(2160, 10251, 38, 44)] * 7
        faults, summary = quiet.card_faults(idle + omnimd, True)
        self.assertEqual((faults, summary['working'], summary['mhz_median']), ([], 4, 2775))
        faults, summary = quiet.card_faults(idle + deepmd, False)
        self.assertEqual((faults, summary['working'], summary['mhz_median']), ([], 17, 2520))
        self.assertEqual(quiet.card_faults(deepmd, True)[0], ['median clock under 2700 MHz'])
        for nothing in (idle, []):
            self.assertEqual(quiet.card_faults(nothing, True)[0], ['no reading of the clock while the card worked'])
            self.assertEqual(quiet.card_faults(nothing, False)[0], [])
        for program in (True, False):
            self.assertEqual(quiet.card_faults([*omnimd, None], program)[0], ['no answer: clock and temperature'])
            self.assertEqual(quiet.card_faults([*omnimd, (2775, 10251, 97, 81)], program)[0], ['over 80 degrees'])

    def test_seconds_since_the_last_input(self):
        self.assertEqual(quiet.seconds_between(5000, 6000), 1.0)
        self.assertEqual(quiet.seconds_between(0xFFFFFF00, 0x100), 0.512)       # across the wrap
        self.assertEqual(quiet.seconds_between(1005, 1000), 0.0)                # a key just now, not 49 days ago

    def test_what_a_lost_card_says(self):
        card = quiet.Card.__new__(quiet.Card)
        for status, error in ((9, quiet.DriverLost), (15, quiet.DriverLost), (18, quiet.DriverLost), (999, quiet.DriverLost),
                              (3, quiet.NoAnswer)):
            card.nvml = SimpleNamespace(question=lambda: status)
            with self.assertRaises(error):
                card.ask('question')


class MachineTests(unittest.TestCase):
    """Machine.look with the readings of Windows replaced."""

    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        me = os.getpid()
        self.cpu, self.load = {0: 100.0, me: 1.0, 40: 5.0, 50: 5.0}, {}
        names = self.names = {0: '', me: 'python.exe', 40: 'vmmemWSL', 50: 'another.exe'}
        machine = self.machine = quiet.Machine.__new__(quiet.Machine)
        machine.clock, machine.own, machine.locks = FalseClock(), 'own-', Path(folder.name)
        machine.stop = machine.locks / 'STOP'
        machine.docker = SimpleNamespace(turn=lambda: ('own-1\n', 0.0), answered=None)
        machine.events = SimpleNamespace(turn=lambda: ('', 0.0))
        machine.card = SimpleNamespace(state=lambda: (2760, 10251, 95, 60))
        machine.engines = SimpleNamespace(read=lambda lives: dict(self.load))
        for name, reading in (('processes', lambda: {pid: {'parent': 1, 'created': 1, 'cpu_s': cpu_s, 'name': names[pid]}
                                                     for pid, cpu_s in self.cpu.items()}),
                              ('seconds_since_input', lambda: 1000.0)):
            patch = unittest.mock.patch.object(quiet, name, reading)
            patch.start()
            self.addCleanup(patch.stop)
        machine.known, machine.counted_at = quiet.processes(), machine.clock.now()
        machine.loads, machine.container = dict(machine.NOTHING), False
        machine.forget()

    def look(self, after, *args, **options):
        self.machine.clock.sleep(after)
        look = self.machine.look(*args, **options)
        return round(look['span_s'], 6), look['cores'] and round(look['cores'], 6), look['card'], look['card_pid']

    def test_two_looks_close_together(self):
        self.cpu[50], self.load = 15.0, {(50, '3D'): 4.0}
        self.assertEqual(self.look(5.0), (5.0, 2.0, 4.0, 50))
        # One drawing of the desktop, 50 ms after a look: not counted now, and only as a part of the whole later
        self.cpu[50], self.load = 15.05, {(50, '3D'): 90.0, (40, '3D'): 80.0}
        self.assertEqual(self.look(0.05, True), (0.0, 2.0, 4.0, 50))
        # The container of the short look is still known to be ours when its load is counted
        self.cpu[40], self.cpu[50], self.load = 9.0, 15.1, {(50, '3D'): 1.0, (40, '3D'): 80.0}
        self.assertEqual(self.look(4.95), (5.0, 0.02, 1.0, 50))
        self.assertEqual(self.look(5.0), (5.0, 0.0, 81.0, 40))      # and no longer in the one after

    def test_programs_that_come_and_go_between_two_looks(self):
        with unittest.mock.patch.object(os, 'cpu_count', lambda: 4):
            self.cpu[0], self.cpu[os.getpid()] = 107.0, 1.5         # 13 s of 20 were not idle, half a second of it ours
            self.assertEqual(self.look(5.0, alone=True)[1], 2.5)
            self.cpu[0] = 114.0
            self.assertEqual(self.look(5.0)[1], 0.0)                # beside a program of ours nothing can be said

    def test_a_program_that_is_alone_on_the_card(self):
        """The counters mostly miss one of CUDA then. With nothing of ours the load of the whole card is that of others."""
        # Beside a lone stranger and on the idle desktop, 2026-12-30; the desktop of 2026-11-22 at a load of 30 %
        for state, busy in (((2775, 10251, 99, 52), True), ((2760, 10251, 90, 57), True), ((2760, 10251, 20, 57), True),
                            ((2760, 10251, 19, 57), False), ((2760, 10501, 0, 53), False), ((210, 405, 0, 44), False),
                            ((1110, 810, 30, 37), False)):
            self.machine.card.state = lambda: state
            self.machine.clock.sleep(5.0)
            self.cpu[0] += 5.0 * os.cpu_count()     # idle
            look = self.machine.look(alone=True)
            self.assertEqual((look['card_works'], quiet.calm(look)), (busy, not busy), state)
            self.assertIs(self.machine.look()['card_works'], False)     # beside a program of ours it says nothing
        self.machine.card.state = unittest.mock.Mock(side_effect=quiet.NoAnswer('3'))
        self.machine.clock.sleep(5.0)
        self.cpu[0] += 5.0 * os.cpu_count()
        look = self.machine.look(alone=True)
        self.assertEqual((look['card_works'], look['clock'], quiet.calm(look)), (None, None, False))
        self.assertIs(self.machine.look()['card_works'], False)

    def test_the_answer_of_the_card_after_open_looks(self):
        """It is about all the time since the last one, so the programs of all that time are told apart."""
        start = self.machine.clock.now()
        self.look(5.0)
        self.machine.engines.read = unittest.mock.Mock(side_effect=quiet.NoAnswer('0xc0000bba'))
        self.cpu[50] = 10.0
        for i in range(3):
            self.machine.clock.sleep(5.0)
            look = self.machine.look(container=i == 0)      # a container of ours ran in the first
            self.assertEqual((look['card'], look['card_silent_s'], look['known_to']['card']), (None, 5.0 * i, start + 5.0))
            self.assertEqual(look['cores'], 1.0 if i == 0 else 0.0)     # the processors have their answer
        self.machine.clock.sleep(0.5)
        look = self.machine.look()      # too soon to ask again
        self.assertEqual((look['span_s'], look['card'], look['card_silent_s']), (0.0, None, 10.5))
        self.machine.engines.read = lambda lives: {(40, '3D'): 80.0, (50, '3D'): 3.0}
        del self.cpu[50]                # it has ended meanwhile
        self.machine.clock.sleep(4.5)
        look = self.machine.look()
        self.assertEqual((look['card'], look['card_pid'], look['card_silent_s'], look['known_to']['card']), (3.0, 50, 0.0, look['at']))
        self.assertEqual(self.look(5.0)[2:], (80.0, 40))    # no longer ours, and 50 is no longer known

    def test_what_windows_copies_beside_a_program_of_ours(self):
        copying = {(4, 'eng_3_engtype_Copy'): 40.0, (50, 'eng_0_engtype_3D'): 1.0}
        self.cpu[4], self.names[4], self.load = 1.0, 'System', copying
        self.assertEqual(self.look(5.0, alone=True)[2:], (40.0, 4))     # nothing of ours has run yet
        self.assertEqual(self.look(5.0)[2:], (1.0, 50))
        self.assertEqual(self.look(5.0, alone=True)[2:], (40.0, 4))
        # A look that comes too soon to count: the end of a program of ours is still in the next one
        self.look(0.5)
        self.assertEqual(self.look(4.5, alone=True)[2:], (1.0, 50))
        self.assertEqual(self.look(5.0, alone=True)[2:], (40.0, 4))
        # An answer after open looks is about all the time since the last, in which a program of ours ran for a part
        self.machine.engines.read = unittest.mock.Mock(side_effect=quiet.NoAnswer('0xc0000bba'))
        self.assertEqual(self.look(5.0)[2], None)
        self.assertEqual(self.look(5.0, alone=True)[2], None)
        self.machine.engines.read = lambda lives: dict(copying)
        self.assertEqual(self.look(5.0, alone=True)[2:], (1.0, 50))
        self.assertEqual(self.look(5.0, alone=True)[2:], (40.0, 4))

    def test_until_when_dockers_answer_reaches(self):
        """An answer settles an open look only if its question was asked after that look."""
        machine, lasts = self.machine, [0.2, 0.2, 7.0, 6.0, 0.2, 0.2]
        with tempfile.TemporaryDirectory() as folder:
            def start(command, out, err):
                Path(out).write_text('own-1\n')
                program = FalseProgram(machine.clock, {'err': err, 'mask': None}, lasts.pop(0))
                program.out = out
                return program
            machine.docker = quiet.Question(['docker', 'ps'], f'{folder}/x', machine.clock, start)
            began, found = machine.clock.now(), []
            for _ in range(8):
                machine.clock.sleep(5.0)
                look = machine.look()
                found.append((look['at'] - began, look['containers'], look['known_to']['containers'] - began))
        self.assertEqual(found, [
            (5.0, None, -math.inf),
            (10.0, [], 5.0),
            (15.0, [], 10.0),       # asks what takes 7 s
            (20.0, None, 10.0),     # open
            (25.0, [], 15.0),       # that answer, asked for at 15 s, does not settle the look at 20 s; asks what takes 6 s
            (30.0, None, 15.0),
            (35.0, [], 25.0),       # asked for at 25 s: settles the look at 20 s and not that at 30 s
            (40.0, [], 35.0)])

    def test_an_answer_beside_a_question_that_cannot_be_asked(self):
        """The answer that has just come is not lost with it."""
        machine, starts = self.machine, []
        with tempfile.TemporaryDirectory() as folder:
            def start(command, out, err):
                starts.append(out)
                if len(starts) > 1:
                    raise PermissionError('docker-ps.out is held')
                Path(out).write_text('of-somebody\n')
                program = FalseProgram(machine.clock, {'err': err, 'mask': None}, 0.2)
                program.out = out
                return program
            machine.docker = quiet.Question(['docker', 'ps'], f'{folder}/x', machine.clock, start)
            began, found = machine.clock.now(), []
            for _ in range(3):
                machine.clock.sleep(5.0)
                look = machine.look()
                found.append((look['containers'], look['known_to']['containers'] - began, look['docker_silent_s']))
        self.assertEqual(found, [(None, -math.inf, 0.0), (['of-somebody'], 5.0, 0.0), (None, 5.0, 5.0)])

    def test_a_program_that_began_while_the_card_gave_no_answer(self):
        """Its load is in the answer that settles the look, also with a process id that was ours before."""
        ours, reading = os.getpid() + 1, lambda ran, clock: {'pid_50_3D': (0, clock), **ran}
        for pid, parent, ran in ((60, 1, 0), (ours, os.getpid(), 70), (ours, os.getpid(), 950)):
            with self.subTest((pid, ran)):
                machine = self.machine
                table = {os.getpid(): (1, 1), 50: (1, 1), **({pid: (parent, 5)} if pid == ours else {})}
                machine.engines = quiet.EngineLoad.__new__(quiet.EngineLoad)
                machine.engines.before = {**reading({}, 0), **({f'pid_{pid}_3D': (ran, 0)} if pid == ours else {})}
                machine.engines.raw = unittest.mock.Mock(side_effect=[
                    quiet.NoAnswer('0x1'), quiet.NoAnswer('0x1'), reading({f'pid_{pid}_3D': (900, 1000)}, 1000)])
                with unittest.mock.patch.object(quiet, 'processes', lambda: {
                        p: {'parent': of, 'created': at, 'cpu_s': 0.0, 'name': 'x'} for p, (of, at) in table.items()}):
                    machine.known, machine.counted_at = quiet.processes(), machine.clock.now()
                    machine.forget()
                    self.assertEqual(self.look(5.0)[2], None)
                    table[pid] = (1, 9)         # of nobody we know
                    self.assertEqual(self.look(5.0)[2], None)
                    self.assertEqual(self.look(5.0)[2:], (83.0 if ran == 70 else 90.0, pid))

    def test_an_instance_that_one_reading_leaves_out(self):
        """It is not taken for a new program with the running time of its whole life when it comes back."""
        def reading(clock, **ran):
            return {'pid_7_3D': (0, clock), **{f'pid_{name[1:]}_3D': (value, clock) for name, value in ran.items()}}
        same, other = (1, 1), (1, 9)
        for what, readings, shares in (
                ('left out once', [(reading(1000), same), (reading(2000, p50=9010), same), (reading(3000, p50=9030), same)], [0, 0.5, 2]),
                ('left out twice', [(reading(1000), same), (reading(2000), same), (reading(3000, p50=9030), same)], [0, 0, 1]),
                # Not cut: running time that is entered late is that of a program that works
                ('entered late', [(reading(1000, p50=9000), same), (reading(2000, p50=10800), same)], [0, 180]),
                # Its program has ended, and another one has the id
                ('another program', [(reading(1000), None), (reading(2000, p50=9900), other)], [0, 990]),
                ('another at once', [(reading(1000), other), (reading(2000, p50=9900), other)], [0, 990]),
                ('no answer between', [(None, same), (reading(2000), same), (reading(3000, p50=9030), same)], [None, 0, 1]),
                # Shorter running time than before: since the last reading, not since the kept value
                ('from zero again', [(reading(1000), same), (reading(2000, p50=800), same)], [0, 80]),
                # More than before, but it fits into the time since the last reading: not spread over the time it was away
                ('from zero again after long', [(reading(1000, p50=100), same), (reading(2000), same), (reading(3000), same),
                                                (reading(4000, p50=1000), same)], [10, 0, 0, 100]),
                ('from zero again, entered late', [(reading(1000), same), (reading(2000, p50=1800), same)], [0, 180]),
                # A kept value is of no use for another program with the id
                ('another after a hole', [(reading(1000), same), (reading(2000, p50=9900), other)], [0, 990]),
                ('another in a gap', [(None, other), (reading(2000), other), (reading(3000, p50=9900), other)], [None, 0, 990])):
            with self.subTest(what):
                machine, table = self.machine, {os.getpid(): (1, 1), 7: (1, 1), 50: same}
                machine.engines = quiet.EngineLoad.__new__(quiet.EngineLoad)
                machine.engines.before = reading(0, p50=9000)
                machine.engines.raw = unittest.mock.Mock(side_effect=[quiet.NoAnswer('0x1') if r is None else r for r, _ in readings])
                with unittest.mock.patch.object(quiet, 'processes', lambda: {
                        p: {'parent': of, 'created': at, 'cpu_s': 0.0, 'name': 'x'} for p, (of, at) in table.items()}):
                    machine.known, machine.counted_at = quiet.processes(), machine.clock.now()
                    machine.forget()
                    found = []
                    for _, program in readings:
                        table.pop(50, None)
                        table.update({50: program} if program else {})
                        found.append(self.look(5.0)[2])
                self.assertEqual(found, shares)

    def test_a_program_of_ours_with_the_id_of_another(self):
        """A small program of Windows had it a look before."""
        table, pid = {os.getpid(): (1, 1), 50: (1, 1), 60: (50, 5)}, 60
        with unittest.mock.patch.object(quiet, 'processes', lambda: {
                p: {'parent': of, 'created': at, 'cpu_s': 0.0, 'name': 'x'} for p, (of, at) in table.items()}):
            self.look(5.0)
            table[pid], self.load = (os.getpid(), 9), {(pid, '3D'): 90.0, (50, '3D'): 2.0}
            self.assertEqual(self.look(5.0)[2:], (2.0, 50))

    def test_what_a_failed_reading_leaves(self):
        self.assertEqual(set(self.machine.look()) - {'at'}, set(FalseMachine(FalseClock()).look()) - {'at'})
        look = self.machine.look()
        self.assertEqual((look['clock'], look['log'], look['driver_lost'], look['hap_paused']), (True, True, None, False))
        self.assertEqual(look['containers'], [])
        (self.machine.locks / 'HAP-PAUSED').touch()
        self.assertTrue(self.machine.look()['hap_paused'])
        for error, clock, lost in ((quiet.NoAnswer('3'), None, None), (quiet.DriverLost('gone'), None, 'gone')):
            self.machine.card.state = unittest.mock.Mock(side_effect=error)
            look = self.machine.look()
            self.assertEqual((look['clock'], look['driver_lost']), (clock, lost))
        self.machine.card.state = lambda: (2760, 10251, 95, 60)
        harmless = '<Event><Data>Graphics FECS Exception: Logging error 0x2</Data></Event>'
        for answer, log, lost, harmless_ones in (
                (('', 1.0), True, False, 0), ((None, 1.0), None, False, 0), (('', 60.0), None, False, 0),
                ((harmless, 1.0), True, False, 1), ((f'{harmless}<Event>else</Event>', 1.0), True, True, 1),
                (('not what was asked for', 1.0), None, False, 0)):
            self.machine.events.turn = lambda: answer
            look = self.machine.look()
            self.assertEqual((look['log'], look['driver_lost'] is not None, look['logging_errors']), (log, lost, harmless_ones))

    def test_the_reason_in_the_stop_file(self):
        self.assertIsNone(self.machine.look()['stop'])
        for said, found in ((b'', ''), (b'\xef\xbb\xbfa repair\r\n', 'a repair')):
            self.machine.stop.write_bytes(said)
            self.assertEqual(self.machine.look()['stop'], found)

    def test_a_container_left_behind(self):
        answers = ['own-1\nof-somebody\n', 'of-somebody\n', 'own-1\n', 'own-2\nof-somebody\n']
        self.machine.docker.now = lambda patience_s: answers.pop(0)
        self.assertEqual(self.machine.outlived(), [])       # the first answer may be older than the end of the client
        self.assertEqual(self.machine.outlived(), ['own-2'])
        self.machine.docker.now = unittest.mock.Mock(side_effect=quiet.NoAnswer('docker-ps'))
        self.assertIsNone(self.machine.outlived())


class ProgramTests(unittest.TestCase):
    def test_a_start_cannot_lose_the_program(self):
        """What may fail after the start comes in `held`, when the program is known; and it has no window to be closed."""
        held_to = []
        with tempfile.TemporaryDirectory() as folder, unittest.mock.patch.object(quiet, 'hold_to', held_to.append), \
                unittest.mock.patch.object(quiet, 'kernel32', unittest.mock.MagicMock()), \
                unittest.mock.patch.object(subprocess, 'Popen', unittest.mock.MagicMock()) as popen:
            program = quiet.Program(['x'], f'{folder}/out', f'{folder}/err', mask=0xFFFC)
            self.assertEqual(held_to, [0xFFFC])
            self.assertEqual(popen.call_args.kwargs['creationflags'], 0x08000000 if os.name == 'nt' else 0)
            self.assertFalse(program.held())        # the false Windows gives no mask
            self.assertEqual(held_to, [0xFFFC, quiet.WATCHER_MASK])
            self.assertTrue(quiet.Program(['x'], f'{folder}/out', f'{folder}/err').held())
            self.assertEqual(len(held_to), 2)


class PlanTests(unittest.TestCase):
    def test_the_cases_of_the_rule(self):
        count = {block: (len(turn.OMNIMD[block]), len(turn.DEEPMD[block])) for block in 'ABC'}
        self.assertEqual(count, {'A': (16, 12), 'B': (24, 11), 'C': (12, 3)})
        self.assertEqual({(c['precision'], c['tables']) for c in turn.DEEPMD['C']}, {(turn.F64, False)})
        for block in 'ABC':
            self.assertTrue(all(case in turn.OMNIMD[block] for case in turn.DEEPMD[block]))
        forth, back = turn.round_plan('A', 1), turn.round_plan('A', 2)
        self.assertEqual([slot for slot, _ in forth], ['new', 'old', 'deepmd', 'new again'])
        self.assertEqual(back, [(slot, cases[::-1]) for slot, cases in reversed(forth)])
        forth, back = turn.round_plan('C', 1), turn.round_plan('C', 2)
        self.assertEqual([slot for slot, _ in forth], ['new', 'deepmd skin 0', 'deepmd skin 2', 'new again'])
        self.assertEqual(back, [(slot, cases[::-1]) for slot, cases in reversed(forth)])
        self.assertEqual([cases for slot, cases in forth if slot in turn.SKINS], [turn.DEEPMD['C']] * 2)

    def test_how_much_a_sample_does(self):
        self.assertEqual((turn.evaluations(0.2), turn.evaluations(522.0), turn.evaluations(9000.0)), (10000, 4, 1))
        self.assertEqual([turn.deepmd_steps(ms) for ms in (5.0, 277.0, 1199.0, 1201.0, 9000.0)], [1000, 50, 50, 5, 1])
        self.assertEqual(turn.deepmd_steps(277.0, turn.BETWEEN_SECONDS), 19)
        self.assertEqual([turn.dynamics_steps(ms) for ms in (14.0, 30.0, 200.0)], [2143, 1000, 1000])

    def samples(self, block, natoms, counts, times=None):
        """counts and times by slot, all of one case."""
        case = next(c for c in turn.OMNIMD[block] if c['natoms'] == natoms)
        return turn.name(case), [
            {'block': block, 'slot': slot, 'case': turn.name(case), 'head': False, 'counts': i < n, 'ms': (times or {}).get(slot, 1.0)}
            for slot, n in counts.items() for i in range(turn.ROUNDS[block])]

    def measured(self, block, natoms, counts, times=None):
        case, samples = self.samples(block, natoms, counts, times)
        return turn.summarize(samples)[case]

    def test_four_of_five_and_three_of_three(self):
        full = {'new': 4, 'old': 4, 'deepmd': 4, 'new again': 4}
        self.assertTrue(self.measured('A', 1536, full)['measured'])
        for slot in full:
            item = self.measured('A', 1536, {**full, slot: 3})
            self.assertEqual((item['measured'], item['why']), (False, f'too few samples: {slot}'))
        self.assertTrue(self.measured('A', 98304, {'new': 4, 'old': 4, 'new again': 4})['measured'])    # no DeePMD-kit there
        three = {'new': 3, 'old': 3, 'deepmd': 3, 'new again': 3}
        self.assertTrue(self.measured('B', 192, three)['measured'])
        self.assertFalse(self.measured('B', 192, {**three, 'deepmd': 2})['measured'])
        # In C with both rows of DeePMD-kit
        full = dict.fromkeys(turn.SLOTS['C'], 4)
        self.assertTrue(self.measured('C', 88, full)['measured'])
        for row in turn.SKINS:
            item = self.measured('C', 88, {**full, row: 3})
            self.assertEqual((item['measured'], item['why']), (False, f'too few samples: {row}'))

    def test_the_control(self):
        for block, natoms, again, good in (('A', 1536, 1.019, True), ('A', 1536, 1.021, False), ('A', 1536, 0.979, False),
                                           ('A', 192, 1.049, True), ('A', 192, 1.051, False), ('C', 224, 1.049, True)):
            item = self.measured(block, natoms, dict.fromkeys(turn.SLOTS[block], 5), {'new again': again})
            self.assertEqual(item['measured'], good, (natoms, again))

    def test_what_is_said_of_two_builds(self):
        full = {'new': 5, 'old': 5, 'deepmd': 5, 'new again': 5}
        for old, said in ((1.019, 'no change shown'), (1.03, 'faster'), (0.97, 'slower')):
            item = self.measured('A', 1536, full, {'old': old, 'deepmd': 4.0})
            self.assertEqual(item['new_over_old']['said'], said)
            self.assertEqual(item['deepmd_over_new'],
                             {'of': 'deepmd', 'least': 4.0, 'median': 4.0, 'both_go_into_the_readme': False})
        # The larger of the limit, 5 % for a small frame and 2 % for others, and twice the control
        for natoms, old, again, beyond, said in ((192, 1.04, 1.01, 0.05, 'no change shown'), (192, 1.06, 1.01, 0.05, 'faster'),
                                                 (192, 1.06, 1.03, 0.06, 'no change shown'),
                                                 (1536, 1.03, 0.981, 0.038, 'no change shown'),
                                                 (1536, 1.05, 0.981, 0.038, 'faster')):
            item = self.measured('A', natoms, full, {'old': old, 'new again': again})
            self.assertEqual(item['new_over_old']['said'], said, (natoms, old, again))
            self.assertAlmostEqual(item['beyond'], beyond)

    def test_the_ratios_of_c(self):
        """For float64 nets only; the other cases are measured without DeePMD-kit."""
        samples = [{'slot': slot, 'case': turn.name(case), 'counts': True, 'ms': 1.0}
                   for slot in turn.SLOTS['C'] for case in turn.cases_of(slot, 'C')] * 5
        summary = turn.summarize(samples, ('C',), left_tables={88: False, 169: False, 224: False})
        self.assertEqual([item['measured'] for item in summary.values()], [True] * 12)
        self.assertEqual([case for case, item in summary.items() if 'deepmd_over_new' in item],
                         [f'hap {natoms} float64 nets' for natoms in (88, 169, 224)])

    def test_the_ratio_of_c_is_that_of_the_faster_row(self):
        """The faster by the least, and the medians of the same row, though here that of the other is less."""
        for faster, other in itertools.permutations(turn.SKINS):
            case, samples = self.samples('C', 88, dict.fromkeys(turn.SLOTS['C'], 5), {faster: 9.0, other: 8.2})
            for row, least in ((faster, 8.0), (other, 8.1)):
                next(s for s in samples if s['slot'] == row)['ms'] = least
            item = turn.summarize(samples)[case]
            self.assertEqual(item['deepmd_over_new'], {'of': faster, 'least': 8.0, 'median': 9.0, 'both_go_into_the_readme': True})
            self.assertEqual((item[other]['least'], item[other]['median']), (8.1, 8.2))     # shown all the same

    def test_the_frames_of_c_against_its_tables(self):
        case = turn.grid('C', 'hap', (88,), (turn.F64,), (True,))[0]
        samples = [{'slot': slot, 'case': turn.name(case), 'counts': True, 'ms': 1.0} for slot in turn.SLOTS['C']] * 5
        for left, why in (({88: False}, None), ({88: True}, 'a frame left the tables'),
                          ({}, 'its frames were not held against the tables')):    # the session ended before
            item = turn.summarize(samples, left_tables=left)[turn.name(case)]
            self.assertEqual((item['measured'], item.get('why')), (why is None, why))

    def test_a_block_that_does_not_count(self):
        def block(lost, unmeasured):
            samples = [{'block': 'B', 'head': False, 'counts': i >= lost} for i in range(50)]
            samples += [{'block': 'B', 'head': True, 'counts': False}] * 20         # as planned
            samples += [{'block': 'B', 'head': False, 'counts': False, 'run_again': True}] * 20
            samples += [{'block': 'A', 'head': False, 'counts': False}] * 20        # A is a block by itself
            summary = {i: {'block': 'B', 'measured': i >= unmeasured} for i in range(50)}
            return turn.void(samples, {**summary, 'other': {'block': 'A', 'measured': False}}, 'B')
        self.assertIsNone(block(10, 10))
        self.assertEqual(block(11, 0), '11 of 50 samples do not count')
        self.assertEqual(block(0, 11), '11 of 50 cases are not measured')

    def test_c_needs_all_its_ratios(self):
        def void(block, *lost):
            summary = {case: {'block': block, 'measured': case not in lost} for case in map(turn.name, turn.OMNIMD[block])}
            return turn.void([], summary, block)
        said = 'of the cases with a ratio these are not measured: '
        for case in map(turn.name, turn.OMNIMD['C']):       # one of twelve is less than a fifth
            self.assertEqual(void('C', case), f'{said}{case}' if case.endswith(' float64 nets') else None, case)
        self.assertEqual(void('C', *(f'hap {natoms} float64 tables' for natoms in (88, 169, 224))),
                         '3 of 12 cases are not measured')
        self.assertIsNone(void('A', 'se_e2_a 192 float64 nets'))
        # One row of DeePMD-kit with 3 of 5 samples at one size is enough, and the block is run again
        for row in turn.SKINS:
            samples = [{'block': 'C', 'slot': slot, 'case': turn.name(case), 'head': False, 'ms': 1.0,
                        'counts': i >= 2 or (slot, case['natoms']) != (row, 88)}
                       for slot in turn.SLOTS['C'] for case in turn.cases_of(slot, 'C') for i in range(5)]
            summary = turn.summarize(samples, ('C',), left_tables=dict.fromkeys((88, 169, 224), False))
            why = turn.void(samples, summary, 'C')
            self.assertEqual(why, f'{said}hap 88 float64 nets')
            first = {'record': 'x.json', 'ended': 'then', 'does_not_count': {'A': None, 'C': why}}
            self.assertEqual(turn.blocks_again(first, [f'run x.json {turn.SAMPLED}']), ('C',))

    def test_which_blocks_are_run_again(self):
        first = {'record': 'first.json', 'ended': 'then', 'again': None,
                 'does_not_count': {'A': None, 'B': '11 of 50 samples do not count', 'C': 'x'}}
        # The first session itself, a dry run, and a second session that ended while it waited
        starts = ['then run first.json, manifest sha256 ee', f'run first.json {turn.SAMPLED}', f'dry dry.json {turn.SAMPLED}',
                  'then run second.json, manifest sha256 ee, again after first.json, sha256 aa',
                  'run second.json ended: the STOP file: a repair']
        self.assertEqual(turn.blocks_again(first, starts), ('B', 'C'))
        for refused, said in (({**first, 'again': {'record': 'x.json'}}, 'takes the one that this was after: x.json'),
                              ({**first, 'does_not_count': {'A': None}}, 'no block'),
                              ({'record': 'first.json'}, 'takes the session.json'),       # it has no times
                              ({**first, 'record': 'dry.json'}, 'the next is a plain run'),
                              ({**first, 'record': 'second.json'}, 'the next is a plain run')):
            with self.assertRaisesRegex(ValueError, said):
                turn.blocks_again(refused, starts)
        # Whatever file of the first session is given
        with self.assertRaisesRegex(ValueError, 'there is no third'):
            turn.blocks_again(first, [*starts, f'run second.json {turn.SAMPLED}, again after session.json, sha256 bb'])

    def test_a_second_session_with_another_manifest(self):
        made = {'image': 'i', 'driver': 'd', 'commit': 'c', 'looks': 'every 5 s', 'files': {'rule': 'aa', 'quiet_machine.py': 'bb'}}
        first = {'manifest': {'sha256': 'ff', **made}}      # as the driver writes it into a record
        self.assertEqual(turn.other_than_first(made, first), [])
        for other, said in (({'commit': 'x'}, ['commit']), ({'looks': 'between the samples'}, ['looks']),
                            ({'files': {'rule': 'aa', 'quiet_machine.py': 'cc'}}, ['quiet_machine.py']),
                            ({'files': {'rule': 'aa'}}, ['quiet_machine.py'])):
            self.assertEqual(turn.other_than_first({**made, **other}, first), said)

    def test_a_checkout_that_names_the_new_build(self):
        clean = {'commit': 'c', 'dirty': False}
        self.assertIsNone(turn.not_named(clean))
        said = turn.not_named({**clean, 'dirty': True, 'changes': [' M README.md', '?? mlmd/bench/results/x.json']})
        self.assertEqual(said, 'the checkout of the new build has changes: M README.md, ?? mlmd/bench/results/x.json')
        for unknown in ({**clean, 'dirty': None}, {**clean, 'commit': None}):
            self.assertIn('git gave no answer', turn.not_named(unknown))

    def test_what_a_trial_decides(self):
        def then(cost, error, pairs=10, between=False):
            """omniMD's cost and error are small."""
            return turn.after_trial({'new': {'cost': 0.001, 'error': 0.001, 'pairs': pairs},
                                     'deepmd': {'cost': cost, 'error': error, 'pairs': pairs}}, pairs, between)
        for cost, error in ((0.0099, 0.001), (-0.0099, 0.001), (0.015, 0.008)):         # within 1 % or within twice the error
            self.assertEqual(then(cost, error), 'it may look as the manifest says')
        for cost in (0.017, -0.017):
            self.assertIn('--between', then(cost, 0.008))
            self.assertEqual(then(cost, 0.008, between=True), 'the unit stops, ask the lead')
        for cost in (0.0, 0.1):
            self.assertIn('--pairs 20', then(cost, 0.0101))
            self.assertEqual(then(cost, 0.0101, pairs=20), 'it decides nothing, ask the lead')

    def test_what_a_dry_run_says(self):
        """The first one gives R only if it is valid and had no pause."""
        for pauses, valid, said in ((0, True, 'it had no pause'),
                                    (0, False, 'it had no pause, but that load does not give R'),
                                    (1, True, 'it had a pause (1 in all), so that load does not give R'),
                                    (2, False, 'it had a pause (2 in all), so that load does not give R')):
            record = {'largest_of_others': {'card': 4.04, 'cores': 0.1}, 'pauses': [{}] * pauses}
            self.assertEqual(turn.after_dry(record, valid), ['largest load of other programs: card 4.0 %, cores 0.10', said,
                                                             'valid' if valid else 'not valid'])

    def test_the_models_among_the_files(self):
        """Every model DeePMD-kit runs is named; of HAP's only the frozen graph."""
        with tempfile.TemporaryDirectory() as folder:
            names = {'models': {turn.F64: 'm64', turn.F32: 'm32'}, 'compressed_models': {turn.F64: 'c64', turn.F32: 'c32'}}
            for model in turn.FOLDERS.values():
                Path(folder, model).mkdir(exist_ok=True)
                Path(folder, model, 'manifest.json').write_text(json.dumps(names))
            here = {name: Path(folder) for name in ('rule', 'busy_check', 'new', 'old', 'water', 'hap')}
            files = turn.files_of(SimpleNamespace(**here, hap_pb=Path(folder, 'model-0.pb')))
        for case in [case for block in 'ABC' for case in turn.DEEPMD[block]]:
            self.assertIn(f'{case["model"]} {case["precision"]} {"tables" if case["tables"] else "nets"}', files)
        self.assertEqual(files['hybrid float32 tables'].name, 'c32.pth')
        self.assertEqual({label: path.name for label, path in files.items() if label.startswith('hap float')},
                         {'hap float64 nets': 'model-0.pb'})

    def test_what_the_manifest_names(self):
        manifest = {'image': 'i', 'driver': 'd', 'commit': 'c', 'looks': 'every 5 s', 'files': {'rule': '1', 'x.py': '2'}}
        found = {k: v for k, v in manifest.items() if k != 'looks'}
        self.assertEqual(turn.changed(found, manifest), [])
        self.assertEqual(turn.changed({**found, 'commit': None}, {**manifest, 'commit': None}), ['commit'])
        self.assertEqual(turn.changed({**found, 'driver': 'e', 'files': {'rule': '0', 'y.py': '2'}}, manifest),
                         ['driver', 'rule', 'x.py', 'y.py'])
        for script in ('timings_report.py', 'alternated_report.py', 'timings_in_turn.py', turn.OLD_RECORD.name):
            self.assertTrue(turn.SCRIPTS[script].is_file(), script)

    def test_ten_minutes_of_the_idle_desktop(self):
        clock = FalseClock()
        machine = FalseMachine(clock)
        machine.events = [(1100.0, 1101.0, {'cores': None, 'card': SOME_CARD}), (1200.0, 1201.0, {'card_works': True}),
                          (1300.0, 1301.0, {'card_works': None})]
        found = turn.idle(machine, clock)
        self.assertEqual(found['card_works'], {'no answer': 1, 'least': False, 'median': False, 'largest': True})
        self.assertEqual(found['card'], {'no answer': 0, 'least': IDLE_CARD, 'median': IDLE_CARD, 'largest': SOME_CARD})
        self.assertEqual((found['cores']['no answer'], found['cores']['largest']), (1, IDLE_CORES))
        self.assertEqual(found['card memory']['median'], IDLE_MEMORY)
        self.assertEqual(clock.now(), 1600.0)

    def test_the_list_of_starts(self):
        with tempfile.TemporaryDirectory() as folder:
            starts = Path(folder, 'starts.txt')
            turn.note(starts, 'one')
            costs = {'new': {'cost': 0.001, 'error': 0.0025, 'pairs': 10}, 'deepmd': {'cost': -0.0123, 'error': 0.005, 'pairs': 10}}
            turn.note(starts, f'two; {turn.said_of(costs)}')
            self.assertEqual(starts.read_text(encoding='utf-8'),
                             'one\ntwo; cost of the watcher: new +0.10% (error 0.25%, 10 pairs), '
                             'deepmd -1.23% (error 0.50%, 10 pairs)\n')

    def test_an_energy_deepmd_kit_printed(self):
        """Prints of 2026-11-22 against the CPU's float64: the float32 model is off by more than its last digit."""
        def case(precision, natoms=192):
            return {'natoms': natoms, 'precision': precision}
        reference = -9966.463308185688
        self.assertTrue(turn.energy_alike('-9966.4633', reference, case(turn.F64)))
        self.assertFalse(turn.energy_alike('-9966.4631', reference, case(turn.F64)))
        self.assertTrue(turn.energy_alike('-9966.4631', reference, case(turn.F32)))
        self.assertTrue(turn.energy_alike('-79731.705', -79731.70647, case(turn.F32, 1536)))
        self.assertFalse(turn.energy_alike('-9966.4628', reference, case(turn.F32)))    # 2.6e-6 eV per atom
        # In C the print has three decimals
        self.assertTrue(turn.energy_alike('-58819.425', -58819.42461034597, case(turn.F64, 169)))
        self.assertFalse(turn.energy_alike('-58819.426', -58819.42461034597, case(turn.F64, 169)))

    def test_an_agreement_that_says_nothing_of_the_tables(self):
        with tempfile.TemporaryDirectory() as folder:
            result = {'natoms': 1, 'energy': -1.0, 'forces': [[0.0] * 3], 'virial': [[0.0] * 3] * 3}
            for file in ('reference', 'out'):
                Path(folder, file).write_text(json.dumps(result) + '\n')
            programs = turn.Programs.__new__(turn.Programs)
            programs.files = {'se_e2_a reference': Path(folder, 'reference')}
            ended = SimpleNamespace(poll=lambda: 0, out=f'{folder}/out', err=f'{folder}/err')
            Path(folder, 'err').write_text('device: a card\n')
            self.assertEqual(programs.differences('se_e2_a', 1, ended), {'energy_per_atom': 0.0, 'force_max': 0.0})
            # As omnimd-native-gpu-eval writes them
            for said in ('note: frame 1 left the embedding table range; the exact networks were used',
                         'warning: frame 1 has more neighbors than sel; nearest kept'):
                Path(folder, 'err').write_text(f'device: a card\n{said}\n')
                with self.assertRaises(turn.End):
                    programs.differences('se_e2_a', 1, ended)

    def test_the_frames_of_a_run_through_the_evaluator(self):
        with tempfile.TemporaryDirectory() as folder:
            programs = turn.Programs.__new__(turn.Programs)
            programs.files = {'new evaluator': 'eval.exe', 'hap native': 'native'}
            programs.work, programs.count = Path(folder), 0
            lines = [{'kind': 'header'}, {'kind': 'frame', 'frame': {'positions': [1]}, 'step': 0},
                     {'kind': 'frame', 'frame': {'positions': [2]}, 'step': 50}, {'kind': 'completed'}]
            Path(folder, 'long.jsonl').write_text('\n'.join(map(json.dumps, lines)) + '\n')
            launch = programs.dynamics('long.jsonl')
            self.assertEqual(turn.json_lines(launch['stdin']), [{'positions': [1]}, {'positions': [2]}])
            self.assertEqual(launch['command'], ['eval.exe', 'native', '--precision', 'float64', '--compress', '0.5'])
            Path(folder, 'out').write_text('{}\n')
            for said, left in (('tables: 3 MiB\n', False),
                               ('note: frame 2 left the embedding table range; the exact networks were used\n', True)):
                Path(folder, 'err').write_text(said)
                ended = SimpleNamespace(poll=lambda: 0, out=f'{folder}/out', err=f'{folder}/err')
                self.assertEqual(programs.left_tables(ended), left)
            Path(folder, 'out').write_text('')      # nothing evaluated says nothing of the tables
            with self.assertRaises(turn.End):
                programs.left_tables(ended)


class LammpsTests(unittest.TestCase):
    FRAME = {'species': ['H', 'O'], 'positions': [[0.1, 0.2, 0.3], [1.0, 2.0, 3.0]],
             'cell': [[9.424, 0.0, 5.770535717582328e-16], [-4.712, 8.161423405264552, 5.770535717582328e-16], [0.0, 0.0, 13.758]]}

    def test_the_data_file(self):
        text = lammps_case.data_file(self.FRAME, ['O', 'H'])
        self.assertIn('2 atoms\n2 atom types\n', text)
        self.assertIn('0.0 8.161423405264552 ylo yhi\n0.0 13.758 zlo zhi\n-4.712 0.0 0.0 xy xz yz\n', text)
        self.assertTrue(text.endswith('1 2 0.1 0.2 0.3\n2 1 1.0 2.0 3.0\n'))
        turned = dict(self.FRAME, cell=[[9.4, 0.01, 0.0], [0.0, 8.0, 0.0], [0.0, 0.0, 13.0]])
        with self.assertRaises(ValueError):
            lammps_case.data_file(turned, ['O', 'H'])

    def test_the_input(self):
        held = lammps_case.input_file('/out/a.data', '/model/m.pth', ['O', 'H'], 20, 1000)
        self.assertIn('mass 1 15.999\nmass 2 1.008\npair_style deepmd /model/m.pth\npair_coeff * * O H\n', held)
        self.assertIn('timestep 1.0e-9\n', held)        # ps
        self.assertTrue(held.endswith('run 20\nrun 1000\n'))
        self.assertNotIn('neigh', held)                 # LAMMPS' default skin
        moving = lammps_case.input_file('/out/a.data', '/model/m.pb', ['Ca', 'O'], 500, 2500, skin=0.0)
        self.assertIn('pair_style deepmd /model/m.pb\n', moving)
        # LAMMPS' default skin is written out, and nothing else differs
        self.assertEqual(lammps_case.input_file('/out/a.data', '/model/m.pb', ['Ca', 'O'], 500, 2500, skin=2.0),
                         moving.replace('neighbor 0.0 bin\n', 'neighbor 2.0 bin\n'))
        # With a skin of 0 it is that of the HAP runs from the neighbor settings to the first run
        ours, theirs = (text[text.index('neighbor'):text.index('run ')] for text in (moving, hap_lammps.INPUT))
        self.assertTrue(ours.startswith('neighbor 0.0 bin\nneigh_modify every 1 delay 0 check yes\n'))
        self.assertEqual(ours, theirs)
        self.assertTrue(moving.endswith('run 500\nrun 2500\n'))

    def test_the_container(self):
        """In C the frozen graph, the threads of the HAP runs and the skin of the row; in A the image's threads, LAMMPS' skin
        and a compressed model for tables."""
        with tempfile.TemporaryDirectory() as folder:
            Path(folder, 'frame.jsonl').write_text(json.dumps(self.FRAME) + '\n')
            programs = turn.Programs.__new__(turn.Programs)
            programs.work, programs.own, programs.count, programs.image = Path(folder), 'own-', 0, 'sha256:x'
            programs.hap_types, programs.hap_atoms = ['H', 'O'], [2]
            programs.files = {'hap frames': Path(folder, 'frame.jsonl'), 'se_e2_a 2': Path(folder, 'frame.jsonl'),
                              'hap float64 nets': Path(folder, 'm.pb'),
                              'se_e2_a float64 tables': Path(folder, 'water-compressed.pth')}
            for program, block, model, tables, file, threads, skin in (
                    ('deepmd skin 0', 'C', 'hap', False, 'm.pb', lammps_case.HAP_THREADS, ['neighbor 0.0 bin']),
                    ('deepmd skin 2', 'C', 'hap', False, 'm.pb', lammps_case.HAP_THREADS, ['neighbor 2.0 bin']),
                    ('deepmd', 'A', 'se_e2_a', True, 'water-compressed.pth', [], [])):
                launch = programs.prepare(program, turn.grid(block, model, (2,), (turn.F64,), (tables,))[0], (500, 2500))
                self.assertIn(f'-{program.replace(" ", "-")}-{model}-2-', launch['err'])
                command = launch['command']
                given = [command[i + 1] for i, word in enumerate(command) if word == '-e']
                self.assertEqual(given, ['OMPI_ALLOW_RUN_AS_ROOT=1', 'OMPI_ALLOW_RUN_AS_ROOT_CONFIRM=1', *threads])
                text = Path(launch['err']).with_suffix('.in').read_text()
                self.assertIn(f'pair_style deepmd /model/{file}\n', text)
                self.assertEqual([line for line in text.splitlines() if line.startswith('neighbor')], skin)
        self.assertEqual(lammps_case.HAP_THREADS, ['OMP_NUM_THREADS=2', 'DP_INTRA_OP_PARALLELISM_THREADS=2',
                                                   'DP_INTER_OP_PARALLELISM_THREADS=1'])

    TABLE = '   Step          Temp          E_pair         E_mol          TotEng         Press     \n'
    LOG = (TABLE + '         0   300           -9966.4631      0             -9959.0565      4006.6322    \n'
           'Loop time of 1.02982 on 1 procs for 20 steps with 192 atoms\n\nNeighbor list builds = 0\nrun 1000\n'
           + TABLE + '        20   300.02        -9966.4631      0             -9959.0565      4006.6322    \n'
           'Loop time of 8.82699 on 1 procs for 1000 steps with 192 atoms\nNeighbor list builds = 3\n')

    def test_the_log(self):
        warm, timed = lammps_case.read_log(self.LOG)
        self.assertEqual((warm['steps'], warm['builds'], warm['rows'][0]['E_pair']), (20, 0, '-9966.4631'))
        self.assertEqual((timed['steps'], timed['loop_s'], timed['builds'], timed['rows'][0]['Temp']), (1000, 8.82699, 3, '300.02'))
        self.assertEqual(lammps_case.read_log(self.TABLE + 'ERROR: out of memory\n'), [])

    def test_a_sample_by_its_log(self):
        """New lists and another temperature are a fault of held atoms, but of neither row of C."""
        programs = turn.Programs.__new__(turn.Programs)
        with tempfile.TemporaryDirectory() as folder:
            Path(folder, 'run.log').write_text(self.LOG)
            ended = SimpleNamespace(poll=lambda: 0, err=f'{folder}/run.err')
            for program, block, faults in (
                    ('deepmd', 'A', ['the held run rebuilt its neighbor list', 'the held run left 300 K']),
                    ('deepmd skin 0', 'C', []), ('deepmd skin 2', 'C', [])):
                ms, why, said = programs.read(program, turn.DEEPMD[block][0], (20, 1000), ended)
                self.assertAlmostEqual(ms, 8.82699)
                self.assertEqual((why, said['energy'], said['neighbor_list_builds']), (faults, '-9966.4631', [0, 3]))


class EngineTests(unittest.TestCase):
    CASE = turn.grid('C', 'hap', (2,), (turn.F32,), (True,))[0]

    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.folder = Path(folder.name)

    def test_one_run_of_eleven_thousand_steps(self):
        (self.folder / 'frame.jsonl').write_text(json.dumps(LammpsTests.FRAME) + '\n')
        programs = turn.Programs.__new__(turn.Programs)
        programs.work, programs.count, programs.hap_atoms = self.folder, 0, [2]
        programs.files = {'hap frames': self.folder / 'frame.jsonl', 'hap native': self.folder / 'native', 'new engine': 'mlmd'}
        launch = programs.prepare('new', self.CASE, turn.DYNAMICS_OMNIMD)
        self.assertEqual(launch['command'][:2], ['mlmd', 'run'])
        self.assertEqual(json.loads(Path(launch['command'][2]).read_text())['steps'], 11000)

    def test_its_time_is_what_it_says_itself(self):
        """The line as report_rate of the engine's main.rs writes it."""
        said = 'omnimd-mlmd: 11000 steps of 1 system(s) in 3.165 s, 0.2877 ms per step\n'
        whole = {'kind': 'completed', 'final_step': 11000, 'truncated_evaluations': 0}
        programs = turn.Programs.__new__(turn.Programs)
        failed = 'the program failed: '
        for code, err, last, ms, why in (
                (0, f'device: a card\n{said}', whole, 0.2877, []),
                (0, said, {**whole, 'truncated_evaluations': 3}, 0.2877, ['a frame was cut at sel']),
                (0, 'device: a card\n', whole, None, [f'{failed}no time in its output']),
                (0, said.replace('11000', '1000'), whole, None, [f'{failed}no time in its output']),
                (0, said.replace('1 system', '8 system'), whole, None, [f'{failed}no time in its output']),
                (0, said, {**whole, 'final_step': 50}, None, [f'{failed}its trajectory is not complete']),
                (1, said, whole, None, [f'{failed}exit code 1'])):
            with self.subTest(why=why, err=err):
                (self.folder / 'run.err').write_text(err)
                (self.folder / 'run.jsonl').write_text('{"kind": "header"}\n' + json.dumps(last) + '\n')
                ended = SimpleNamespace(poll=lambda: code, err=str(self.folder / 'run.err'))
                facts = {'output': 'run', **({'trajectory': 'run.jsonl'} if ms else {})}
                self.assertEqual(programs.read('new', self.CASE, 11000, ended), (ms, why, facts))


class FalseSession:
    """Ends as soon as it got as far as samples."""

    def __init__(self, *what, sampled, **options):
        self.sampled, self.record = sampled, {}

    def go(self, stages):
        self.sampled()
        self.record['ended_because'] = 'complete'
        return True


class MainTests(unittest.TestCase):
    """What a start writes into starts.txt, and which are refused, with everything behind it false."""
    FIRST = f'run first.json {turn.SAMPLED}'

    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.folder, self.checkout = Path(folder.name), {'commit': 'c', 'dirty': False}
        manifest = {'image': 'i', 'driver': 'd', 'commit': 'c', 'looks': 'every 5 s', 'files': {}}
        (self.folder / 'manifest.json').write_text(json.dumps(manifest))
        (self.folder / 'first.json').write_text(json.dumps({
            'record': 'first.json', 'ended': 'then', 'again': None, 'does_not_count': {'A': None, 'B': 'x'},
            'manifest': {'sha256': 'ff', **manifest}}))
        (self.folder / 'starts.txt').write_text(self.FIRST + '\n')

    def start(self, out, *options):
        """(the exit code, None if it was refused; what it said of an error; the new lines of starts.txt)"""
        starts, err = self.folder / 'starts.txt', io.StringIO()
        starts.touch()
        before = len(starts.read_text().splitlines())
        argv = ['timings_in_turn.py', 'run', str(self.folder / out), '--manifest', str(self.folder / 'manifest.json'),
                '--work', str(self.folder / f'work-{out}'), '--image', 'i', *options]
        for option in ('rule', 'water', 'hap', 'hap-pb', 'new', 'new-repo', 'old', 'busy-check', 'locks', 'p3'):
            argv += [f'--{option}', str(self.folder)]

        def question(command, stem, clock):
            answer = 'i\n' if command[0] == 'docker' else json.dumps({'checkout': self.checkout})
            return SimpleNamespace(now=lambda patience_s: answer)
        with unittest.mock.patch.dict(os.environ), unittest.mock.patch.object(sys, 'argv', argv), \
                unittest.mock.patch.multiple(quiet, Question=question, Machine=lambda *a: SimpleNamespace(driver=lambda: 'd')), \
                unittest.mock.patch.multiple(turn, files_of=lambda args: {}, provenance_command=lambda *a: ['provenance'],
                                             Programs=lambda *a: None, Session=FalseSession, stages=lambda *a: []), \
                contextlib.redirect_stdout(io.TextIOWrapper(io.BytesIO())), contextlib.redirect_stderr(err):
            try:
                code = turn.main()
            except SystemExit:
                code = None
        return code, err.getvalue(), starts.read_text().splitlines()[before:]

    def test_a_second_session_but_no_third(self):
        again = ('--again', str(self.folder / 'first.json'))
        digest = turn.sha256(self.folder / 'first.json')
        code, _, lines = self.start('second.json', *again)
        self.assertEqual((code, len(lines)), (0, 3))
        self.assertTrue(lines[0].endswith(f', again after first.json, sha256 {digest}'), lines[0])
        self.assertEqual(lines[1:], [f'run second.json got as far as samples, again after first.json, sha256 {digest}',
                                     'run second.json ended: complete'])
        code, error, lines = self.start('third.json', *again)
        self.assertIsNone(code)
        self.assertIn('there is no third', error)
        self.assertEqual(len(lines), 2)         # it is listed all the same
        self.assertTrue(lines[1].startswith('run third.json ended before it waited: a second session'))

    def test_a_second_session_with_another_manifest_is_listed_as_such(self):
        first = self.folder / 'first.json'
        record = json.loads(first.read_text())
        record['manifest']['driver'] = 'e'
        first.write_text(json.dumps(record))
        code, _, lines = self.start('second.json', '--again', str(first))
        self.assertEqual((code, len(lines)), (0, 4))
        for line in lines[1:3]:
            self.assertTrue(line.endswith(', NOT with the manifest of the first session: driver'), line)
        code, error, _ = self.start('third.json', '--again', str(first))    # that line still counts as the second session's
        self.assertIsNone(code)
        self.assertIn('there is no third', error)

    def test_no_second_plain_run(self):
        (self.folder / 'starts.txt').write_text(f'dry dry.json {turn.SAMPLED}\nrun waited.json ended: the STOP file: a repair\n')
        code, _, lines = self.start('one.json')
        self.assertEqual((code, lines[1]), (0, f'run one.json {turn.SAMPLED}'))
        for out in ('two.json', 'three.json'):      # nor does the refusal of the first change that
            code, error, lines = self.start(out)
            self.assertIsNone(code)
            self.assertIn('after it there is only --again', error)
            self.assertTrue(lines[1].startswith(f'run {out} ended before it waited: '), lines)

    def test_another_run_went_while_this_one_waited(self):
        starts = self.folder / 'starts.txt'
        for options, first in (((), ''), (('--again', str(self.folder / 'first.json')), self.FIRST + '\n')):
            starts.write_text(first)
            after = ', again after first.json, sha256 aa' if options else ''

            def go(session, stages, line=f'run other.json {turn.SAMPLED}{after}\n'):
                turn.note(starts, line.rstrip())
                with self.assertRaises(turn.End):
                    session.sampled()
                session.record['ended_because'] = 'x'
                return False
            with unittest.mock.patch.object(FalseSession, 'go', go):
                code, _, lines = self.start('late.json' if options else 'late-plain.json', *options)
            self.assertEqual(code, 1)
            self.assertFalse(any(line.startswith('run late') and turn.SAMPLED in line for line in lines), lines)

    def test_a_checkout_with_changes(self):
        self.checkout = {'commit': 'c', 'dirty': True, 'changes': ['?? x.json']}
        (self.folder / 'starts.txt').unlink()
        code, error, lines = self.start('run.json')
        self.assertIsNone(code)
        for said in (error, lines[-1]):
            self.assertIn('the checkout of the new build has changes: ?? x.json', said)

    def test_pairs_are_for_a_trial(self):
        code, error, lines = self.start('run.json', '--pairs', '20')
        self.assertEqual((code, lines), (None, []))
        self.assertIn('--pairs for a trial', error)


class NothingIsKilledTests(unittest.TestCase):
    def test_no_way_to_end_a_program(self):
        """The three files start programs with Popen only and name nothing that ends one."""
        for file in (quiet, turn, lammps_case):
            tree = ast.parse(Path(file.__file__).read_text(encoding='utf-8'))
            for node in ast.walk(tree):
                # Under another name nothing below would see them
                if isinstance(node, ast.ImportFrom):
                    self.assertNotIn(node.module, ('subprocess', 'os', 'signal'))
                if isinstance(node, ast.Import):
                    self.assertFalse([imported.name for imported in node.names
                                      if imported.asname and imported.name in ('subprocess', 'os', 'signal')])
                if isinstance(node, ast.With):      # one of Popen waits at its end
                    for item in node.items:
                        self.assertNotIn('Popen', ast.dump(item.context_expr))
                if isinstance(node, ast.Attribute):
                    self.assertNotIn(node.attr, ('kill', 'killpg', 'terminate', 'send_signal', 'communicate', 'check_call',
                                                 'check_output', 'system', 'wait', 'TerminateProcess', 'TerminateJobObject',
                                                 'NtTerminateProcess'))
                    if isinstance(node.value, ast.Name) and node.value.id == 'subprocess':
                        self.assertEqual(node.attr, 'Popen')
                if isinstance(node, ast.keyword):
                    self.assertNotEqual(node.arg, 'timeout')
                if isinstance(node, ast.Constant) and isinstance(node.value, str):
                    self.assertNotRegex(node.value.lower(), 'taskkill|stop-process|^kill$')
                if isinstance(node, ast.List):
                    words = [getattr(word, 'value', None) for word in node.elts]
                    self.assertFalse({'stop', 'kill', 'rm', 'restart', 'pause'}.intersection(
                        word for word in words if isinstance(word, str)))
                    if words[:1] == ['docker']:
                        self.assertIn(words[1], ('ps', 'run', 'image'))
                if isinstance(node, ast.ImportFrom) and node.module == 'bench_alternated':
                    # That driver ends programs in functions of its own
                    self.assertEqual([imported.name for imported in node.names], ['errors', 'key', 'sha256'])
        self.assertEqual({n for n in dir(quiet.Program) if not n.startswith('_')}, {'held', 'poll'})

    def test_provenance_without_its_limit(self):
        """provenance.py is not among them: it ends what takes longer than two minutes, but not when this driver asks."""
        files = {'provenance.py': 'provenance.py', 'new evaluator': 'a', 'new engine': 'b', 'old evaluator': 'c'}
        command = turn.provenance_command(files, None, 'checkout')
        self.assertIn('--no-limit', command)
        self.assertEqual(command[command.index('--repo') + 1], 'checkout')      # of the build that is timed, not of this file
        path = Path(turn.__file__).resolve().parent.parent / 'scripts' / 'local' / 'provenance.py'
        spec = importlib.util.spec_from_file_location('provenance', path)
        provenance = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(provenance)
        run = unittest.mock.Mock(return_value=SimpleNamespace(returncode=0, stdout='said'))
        for options, limit in ([], 120), (['--no-limit'], None):
            with unittest.mock.patch.object(subprocess, 'run', run), unittest.mock.patch.object(sys, 'argv', ['x', *options]), \
                    unittest.mock.patch.object(provenance, 'describe', lambda *a: provenance.output(['git'])), \
                    contextlib.redirect_stdout(io.TextIOWrapper(io.BytesIO())):
                provenance.main()
            self.assertEqual(run.call_args.kwargs['timeout'], limit)


if __name__ == '__main__':
    unittest.main()
