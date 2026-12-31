"""Tests of timings_report.py on a made-up session beside the record of 2026-11-22: no device.

    python -m unittest discover -s mlmd/bench -p "test_*.py"
"""
import contextlib
import csv
import io
import json
import sys
import tempfile
import unittest
import unittest.mock
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import timings_in_turn as turn
import timings_report

AT = '2026-12-28T02:00:00'

MS = {'new': 1.0, 'new again': 1.01, 'old': 1.5, 'deepmd': 8.0, 'deepmd skin 0': 8.0, 'deepmd skin 2': 6.0}
LOST, APART = 'hybrid 192 float32 tables', 'se_e2_a 1536 float32 nets'


def mhz(block, slot, case):
    """DeePMD-kit has the clocks of 2026-11-22, by precision and by block."""
    if not turn.is_deepmd(slot):
        return 2760
    return {'A': 2775 if ' float64 ' in case else 2520, 'B': 2145, 'C': 2520}[block]


def session():
    """Every case and round of the rule; the samples of a slot go up by 1 %."""
    samples = [{'block': 'A', 'round': 1, 'slot': 'new', 'case': 'se_e2_a 192 float64 nets', 'head': True, 'repeat': False,
                'at': AT, 'counts': False, 'why': [], 'ms': 1.0, 'span': [0.0, 3.0],
                'card': {'mhz_median': 2520, 'celsius_max': 50}}]
    for block, rounds in turn.ROUNDS.items():
        for slot in turn.SLOTS[block]:
            for case in map(turn.name, turn.cases_of(slot, block)):
                for i in range(rounds):
                    lost = (case, slot, i) == (LOST, 'old', 0)
                    samples.append({
                        'block': block, 'round': i + 1, 'slot': slot, 'case': case, 'head': False, 'repeat': False, 'at': AT,
                        'counts': not lost, 'why': ['a load'] if lost else [],
                        'ms': 7.0 if (case, slot, i) == (APART, 'deepmd', 0) else MS[slot] * (1 + 0.01 * i),
                        'span': [0.0, 45.0 if block == 'C' else 10.0],
                        'card': {'mhz_median': mhz(block, slot, case), 'celsius_max': 60}})
    files = {'new evaluator': 'aa', 'new engine': 'bb', 'old evaluator': 'cc',
             **{label: turn.sha256(path) for label, path in turn.SCRIPTS.items()}}
    return {'started': AT, 'ended': AT, 'ended_because': 'complete', 'does_not_count': dict.fromkeys('ABC'),
            'looks': 'every 5 s', 'again': None, 'driver_logging_errors': 2, 'looks_without_answer': {'card': 3, 'containers': 4}, 'starts': [f'{AT} run x.json, manifest sha256 ee'],
            'manifest': {'files': files, 'image': 'sha256:dd', 'driver': '617.42', 'commit': 'abc1234'}, 'samples': samples,
            'summary': turn.summarize(samples, left_tables={88: False, 169: False, 224: True}),
            'pauses': [{'at': AT, 'why': 'key or mouse'}],
            'waits': [{'from': AT, 'to': AT, 'why': ['a lane is held by another: build.1']}],
            'disturbed': [{'at': AT, 'what': 'pilot of new, x', 'why': ['no answer: cores']}]}


class ReportTests(unittest.TestCase):
    def report(self, **changes):
        before = json.loads(turn.OLD_RECORD.read_text(encoding='utf-8'))
        return '\n'.join(timings_report.report({**session(), **changes}, before)).splitlines()

    def rows(self, lines, case):
        return [line for line in lines if line.startswith(f'| {case} |')]

    def test_a_case_of_both_programs(self):
        times, builds, days = self.rows(self.report(), 'se_e2_a 192 float64 nets')
        self.assertEqual(times, '| se_e2_a 192 float64 nets | 1.00 / 1.02 / 1.04 (5) | 1.50 / 1.53 / 1.56 (5) '
                                '| 8.00 / 8.16 / 8.32 (5), 2,775 | 1.01 / 1.03 / 1.05 (5) | +1.0% | 8.0 | 8.0 | no |')
        self.assertEqual(builds, '| se_e2_a 192 float64 nets | 1.50 | 1.00 | -33.3%, faster |')
        # 1.2421 and 10.8657 ms in the record of 2026-11-22
        self.assertEqual(days, '| se_e2_a 192 float64 nets | 1.24 | 1.50 | +20.8%, slower | 10.9 | 8.00 | -26.4%, faster |')

    def test_looks_without_an_answer(self):
        (line,) = [line for line in self.report() if line.startswith('Looks without an answer')]
        self.assertTrue(line.startswith('Looks without an answer: the card 3, Docker 4. '), line)

    def test_deepmd_kits_own_scatter(self):
        """3 % over its 277.186 ms of 2026-11-22, which is beyond the control and the 2 %, but not beyond a scatter of 4 %."""
        case, summary = 'se_e2_a 12288 float64 nets', session()['summary']
        least = 277.186 * 1.03
        for median, said in ((1.01 * least, 'slower'), (1.04 * least, 'no change shown')):
            summary[case]['deepmd'].update(least=least, median=median)
            days = self.rows(self.report(summary=summary), case)[2]
            self.assertTrue(days.endswith(f'| 277 | 286 | +3.0%, {said} |'), days)

    def test_two_ratios_more_than_five_percent_apart(self):
        lines = self.report()
        self.assertIn('| 7.0 | 8.0 | both go into the README |', self.rows(lines, APART)[0])
        self.assertEqual(sum('both go into the README' in line for line in lines), 1)

    def test_a_case_without_deepmd_kit(self):
        times, builds, days = self.rows(self.report(), 'se_e2_a 98304 float64 nets')
        self.assertIn('(5) | - | 1.01', times)
        self.assertTrue(times.endswith('| +1.0% | - | - | - |'))
        self.assertTrue(days.endswith('| - | - | - |'))

    def test_dynamics_apart(self):
        lines = self.report()
        (row,) = self.rows(lines, 'hap 88 float64 nets')
        # Both rows of DeePMD-kit, and the ratios of the faster
        self.assertEqual(row, '| hap 88 float64 nets | 1.00 / 1.02 / 1.04 (5) | 8.00 / 8.16 / 8.32 (5), 2,520 '
                              '| 6.00 / 6.12 / 6.24 (5), 2,520 | 1.01 / 1.03 / 1.05 (5) | +1.0% | 6.0 | 6.0 | no '
                              '| DeePMD-kit skin 2 | 43.2 | 5.4 | 7.2 |')
        self.assertIn('| Case | omniMD, new | DeePMD-kit skin 0, clock in MHz | DeePMD-kit skin 2, clock in MHz '
                      '| omniMD, new again | control | DeePMD-kit over omniMD, by the least | by the medians '
                      '| more than 5 % apart | the ratios are of | omniMD, new, ns per day | DeePMD-kit skin 0, ns per day '
                      '| DeePMD-kit skin 2, ns per day |', lines)
        self.assertGreater(lines.index(row), next(i for i, line in enumerate(lines) if line.startswith('## C, dynamics')))
        self.assertIn('- hap 224 float64 tables: a frame left the tables', lines)
        self.assertIn('- hap 224 float32 tables: a frame left the tables', lines)
        # omniMD's tables have no counterpart there, and the report says so
        self.assertEqual(self.rows(lines, 'hap 88 float64 tables'), [
            '| hap 88 float64 tables | 1.00 / 1.02 / 1.04 (5) | - | - | 1.01 / 1.03 / 1.05 (5) | +1.0% | - | - | - | - '
            '| 43.2 | - | - |'])
        for point in ("omniMD's rows with tables, and those in float32, have no counterpart of DeePMD-kit and no ratio.",
                      'DeePMD-kit can compress such a graph, which was neither timed nor checked here. So C compares nets with '
                      "nets and is not DeePMD-kit's fastest possible setting."):
            self.assertIn(point, ' '.join(lines))

    def test_the_times_of_the_pipeline(self):
        """Those quoted are those of the record, with their date: one model, by the number of atoms."""
        with open(turn.OLD_RECORD.parent / 'hap-lammps-rtx4090-2026-11-10.csv', encoding='utf-8', newline='') as file:
            ms = {row['natoms']: float(row['ms_per_eval']) for row in csv.DictReader(file) if row['route'] == 'lammps-tf-1-model'}
        said = ' '.join(timings_report.PIPELINE.split())
        self.assertIn(f'on 2026-11-10: {ms["88"]:.1f} ms per step at 88 atoms, {ms["169"]:.1f} at 169 and {ms["224"]:.1f} at 224',
                      said)

    def test_what_goes_under_the_table_of_the_readme(self):
        lines = self.report()
        start = lines.index("Directly under the README's table:") + 2
        self.assertEqual(lines[start:lines.index('', start)], [
            '- LAMMPS holds the atoms and never rebuilds its neighbor list, but that list reaches out to 8 angstrom.',
            '- The machine of Docker is held to no cores, omniMD to the performance cores.',
            '- Median clock of the card with se_e2_a at 192 atoms: omniMD in float64 2,760 MHz, omniMD in float32 2,760 MHz, '
            'DeePMD-kit in float64 2,775 MHz, DeePMD-kit in float32 2,520 MHz.',
            '- At 192 atoms most of a DeePMD-kit step does not depend on the number of atoms.'])

    def test_what_is_not_alike(self):
        """The points of section 7; the threads are those of the driver."""
        said = ' '.join(' '.join(self.report()).split())
        openmp, intra, inter = (variable.split('=')[1] for variable in turn.lammps_case.HAP_THREADS)
        for point in ('reaches out to 8 angstrom (LAMMPS\' default skin of 2 angstrom; no other was tried there)',
                      'sums energy and virial in float64; omniMD keeps geometry and the sums that give energy, forces and virial in '
                      'float64, and runs the networks, the stored environment rows and the descriptor with its sums over the neighbors in float32',
                      f'defaults in A and B; in C {openmp} of OpenMP, {intra} within and {inter} between operations',
                      'backend is PyTorch in A and B and TensorFlow in C',
                      'in every step with a skin of 0, as in the HAP runs, and when an atom has moved 1 angstrom with its '
                      'default skin of 2 angstrom; omniMD searches the neighbors in every step',
                      f"In C {turn.DYNAMICS_UNTIMED} untimed steps come before LAMMPS' time, none before omniMD's",
                      "Nose-Hoover (LAMMPS' `fix nvt`) and omniMD's CSVR",
                      'TensorFlow and other numbers of threads were not tried on these cases',
                      'DeePMD-kit is release 3.1.3. The newer 3.2.0 was known',
                      'in A and B DeePMD-kit runs as its image has it', 'by a third with se_e2_a and with the hybrid without se_e3',
                      'The networks of A and B are untrained', 'thresholds were set on this card',
                      f'positions, velocities, forces and virial every {turn.SAMPLE_EVERY} steps, LAMMPS one line'):
            self.assertIn(point, said)
        self.assertNotIn('best case', said)

    def test_what_was_not_measured_or_thrown_away(self):
        lines = self.report()
        (row,) = self.rows(lines, LOST)     # in no comparison
        self.assertTrue(row.startswith(f'| {LOST} | not measured |'))
        for line in (f'- {LOST}: too few samples: old', f'- B, round 1, old, {LOST}, {AT}: a load',
                     f'- pilot of new, x, {AT}: no answer: cores', f'- {AT}: key or mouse',
                     f'- {AT} to {AT}: a lane is held by another: build.1', f'- {AT} run x.json, manifest sha256 ee',
                     '- new build: commit abc1234, evaluator sha256 aa, engine sha256 bb',
                     '1 samples at the head of a slot or of the repeats, as planned. Beside them:'):
            self.assertIn(line, lines)

    def test_the_clocks(self):
        lines = self.report()
        for slot, span in (('deepmd', '2,145 to 2,775'), ('deepmd skin 0', '2,520 to 2,520'), ('deepmd skin 2', '2,520 to 2,520')):
            self.assertIn(f'- {slot}: median clock of a sample {span} MHz, at most 60 degrees', lines)
        self.assertIn('- new: median clock of a sample 2,760 to 2,760 MHz, at most 60 degrees', lines)     # without the head

    def test_what_was_not_run_again(self):
        lines = self.report()
        start = next(i for i, line in enumerate(lines) if line.startswith('## DeePMD-kit, not run again')) + 2
        listed = lines[start:lines.index('', start)]
        self.assertEqual(len(listed), 7 + 3)
        self.assertIn('- se_e3 1536 float64 nets: no result within 1500 s; stopped (2026-11-22)', listed)
        self.assertEqual(sum(line.endswith(' 98304 float64 nets: out of memory (2026-11-22)') for line in listed), 1)
        self.assertEqual(sum(line.endswith(': out of memory (2026-11-22)') for line in listed), 6)
        run_again = {turn.name(case) for block in 'ABC' for case in turn.DEEPMD[block]}
        self.assertFalse([line for line in listed if line[2:].split(':')[0] in run_again])

    def test_a_block_that_does_not_count(self):
        lines = self.report(does_not_count={'A': None, 'B': '9 of 40 samples do not count', 'C': None})
        for line in ('- block A counts',
                     '- **block B does not count: 9 of 40 samples do not count**; it is run once more, whole, in the next quiet '
                     'night; if it is not, the README says so and keeps the table of 2026-11-22 for that block with its date, '
                     'as after two failed sessions'):
            self.assertIn(line, lines)

    def test_a_second_session(self):
        summary = {case: item for case, item in session()['summary'].items() if item['block'] == 'B'}
        lines = self.report(does_not_count={'B': 'x'}, summary=summary, again={'record': 'first.json', 'sha256': 'ff', 'others': []})
        self.assertIn('Second session for block B, after `first.json`: the README shows this one, whatever the first said. Both were '
                      'made with one manifest.', lines)
        other = self.report(again={'record': 'first.json', 'sha256': 'ff', 'others': ['driver', 'quiet_machine.py']})
        self.assertTrue(any(line.endswith('**Its manifest is not that of the first; other: driver, quiet_machine.py.**') for line in other))
        self.assertIn('- **block B does not count: x**; the README keeps the table of 2026-11-22 for that block with its date '
                      'and says that both sessions failed', lines)
        # C has no table of that day
        self.assertEqual(timings_report.then_said('C', True, '2026-11-22'),
                         'the README keeps its present HAP sentences with their dates and says that both sessions failed')
        self.assertEqual([line[3:] for line in lines if line[3:] in timings_report.TITLES.values()], [timings_report.TITLES['B']])

    def test_samples_longer_than_ten_seconds(self):
        def named(lines):
            start = next((i + 2 for i, line in enumerate(lines) if line.startswith('Samples longer than 10 s')), None)
            return start and lines[start:lines.index('', start)]
        self.assertIsNone(named(self.report()))
        # One line for each case and slot of C, 12 + 3 + 3 + 12; those of A and B took 10 s
        long = named(self.report(looks='between the samples'))
        self.assertEqual(len(long), 30)
        self.assertTrue(all(' hap ' in line for line in long))

    def main(self, record):
        """(what main prints, what it says of an error or None)"""
        out, err = io.TextIOWrapper(io.BytesIO(), encoding='utf-8'), io.StringIO()
        with tempfile.TemporaryDirectory() as folder:
            Path(folder, 'record.json').write_text(json.dumps(record), encoding='utf-8')
            with unittest.mock.patch.object(sys, 'argv', ['x', f'{folder}/record.json']), \
                    contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
                try:
                    timings_report.main()
                except SystemExit:
                    pass
        out.flush()
        return out.buffer.getvalue().decode('utf-8'), err.getvalue() or None

    def test_the_driver_was_gone(self):
        """From the session.json: B3 was not complete, so B has too few samples."""
        record = {**session(), 'complete': ['A1', 'A2', 'A3', 'A4', 'A5', 'B1', 'B2'], 'left_tables': {}}
        del record['ended'], record['ended_because']
        record['samples'] = [s for s in record['samples'] if s['block'] != 'C']
        record['pid'] = 7
        with unittest.mock.patch.object(turn.quiet, 'processes', lambda: {7: {'name': 'python.exe'}}):
            said, error = self.main(record)
        self.assertEqual(said, '')
        self.assertIn('that session has not ended: its driver runs, process 7', error)
        with unittest.mock.patch.object(turn.quiet, 'processes', dict):
            said, error = self.main(record)
        self.assertIsNone(error)
        lines = said.splitlines()
        self.assertTrue(any(line.startswith('**Its driver was gone before the end') for line in lines))
        self.assertIn('ended because: the driver was gone, without an end.', said)
        self.assertIn('- block A counts', lines)
        for block in 'BC':
            self.assertTrue(any(line.startswith(f'- **block {block} does not count: ') for line in lines), block)
        self.assertFalse(any(line.startswith('**Its driver') for line in self.report()))

    def test_a_dry_run_has_no_report(self):
        self.assertIn('show no times', self.main({'samples': []})[1])

    def test_a_changed_report_program_prints_nothing(self):
        record = session()
        said, error = self.main(record)
        self.assertIsNone(error)
        self.assertTrue(said.startswith('# omniMD and DeePMD-kit timed in turn'))
        for label in ('timings_report.py', turn.OLD_RECORD.name):
            files = {**record['manifest']['files'], label: 'another'}
            said, error = self.main({**record, 'manifest': {**record['manifest'], 'files': files}})
            self.assertEqual(said, '')
            self.assertIn(f'not what the manifest names: {label}', error)


if __name__ == '__main__':
    unittest.main()
