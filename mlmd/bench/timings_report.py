"""What section 7 of the unit-8 rule asks of a session of `timings_in_turn.py run`, in Markdown.

    python timings_report.py RECORD.json

If the driver of a session was gone without an end, RECORD.json is the session.json of its work directory.

Times are ms per evaluation, or per step in block C: least / median / largest (number of samples). The numbers and
what counts come from the record; nothing is decided here but the words for the changes since 2026-11-22, which
follow the same limits as those between the two builds, and for DeePMD-kit its own scatter too. It prints nothing if
this file, the driver's or the record of 2026-11-22 is not the one that the manifest of the session names.
"""
import argparse
import json
import statistics
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from alternated_report import fmt, once_results
from bench_alternated import sha256
from timings_in_turn import BETWEEN_SECONDS, F32, F64, LOOKS, OLD_RECORD, SCRIPTS, SLOTS, closed, compared, is_deepmd

TITLES = {'A': 'A, water, se_e2_a', 'B': 'B, water, the other descriptors',
          'C': 'C, dynamics of a trained HAP model, NVT at 300 K, steps of 0.5 fs'}
FLOAT32 = """Float32 is not the same thing in the two programs: DeePMD-kit computes geometry, networks and forces in float32 and
sums energy and virial in float64; omniMD keeps geometry and the sums that give energy, forces and virial in float64, and runs
the networks, the stored environment rows and the descriptor with its sums over the neighbors in float32."""
NOT_ALIKE = """- In A and B LAMMPS holds the atoms and never rebuilds its neighbor list, but that list reaches out to 8 angstrom
  (LAMMPS' default skin of 2 angstrom; no other was tried there); omniMD searches the neighbors in every evaluation.
- Alike in this: both form the virial of the whole system in every step. LAMMPS' pair style asks DeePMD-kit for it with
  the energy and the forces each time (read in the source of v3.1.3: `pair_deepmd.cpp`, and for the PyTorch backend
  `DeepPotPT.cc` and `transform_output.py`).
- DeePMD-kit is release 3.1.3. The newer 3.2.0 was known (`mlmd/deepmd/BACKEND_GUIDE.md`) and was not timed.
- DeePMD-kit's backend is PyTorch in A and B and TensorFlow in C. In A and B it was run in one way only: that backend,
  the default skin, the image's threads, one rank. TensorFlow and other numbers of threads were not tried on these cases,
  so A and B too are not shown to be its fastest setting.
- The networks of A and B are untrained. omniMD's tables are as long as the network needs, and there they are short: 178
  pieces in float32 and 1,350 in float64 for the model of A, 366 to 673 and 2,688 to 4,344 for those of B, against 5,659
  and 44,096 for the model of C. What that does to a whole evaluation was not measured. A probe of the lookup alone
  (2026-11-21, 178 against 4,576 pieces, float32) took 18 % longer with the longer table at pieces in random order and 6 %
  less in runs of 64 rows. There is no ratio with tables for a trained model.
- omniMD's thresholds were set on this card, some of them with these frames of water; in A and B DeePMD-kit runs as its image
  has it.
- DeePMD-kit runs on Linux in Docker, whose machine is held to no cores and may land on the efficiency cores; omniMD
  runs on Windows, held to the performance cores.
- The desktop's own programs kept about one processor busy (median 1.04 in ten minutes of the idle desktop, 2026-12-30).
  Only more than 1.5 for 10 s takes a sample away. What such a load does to the times of each program was not measured.
  The largest one of the session is in the record, beside the samples it took. Docker's own programs on Windows are not
  counted as others while a container of DeePMD-kit runs: they are a part of what running it in Docker costs.
  What Windows itself (`System`) copies on the card is not counted as others' either while the session goes, beside both programs.
- The least clock of the card, 2,700 MHz, is asked of omniMD's samples only. At 192 atoms in float32 DeePMD-kit loads
  the card by a third with se_e2_a and with the hybrid without se_e3, and the card then runs slower by itself; those
  samples count.
- The two float32, as said above the tables.
- The tables are of different kinds: uniform steps in DeePMD-kit, pieces of uneven length in omniMD.
- DeePMD-kit's threads: the image's defaults in A and B; in C 2 of OpenMP, 2 within and 1 between operations.
- In C the thermostats differ: Nose-Hoover (LAMMPS' `fix nvt`) and omniMD's CSVR.
- In C LAMMPS makes a new neighbor list in every step with a skin of 0, as in the HAP runs, and when an atom has moved
  1 angstrom with its default skin of 2 angstrom; omniMD searches the neighbors in every step. No other skin was timed.
- In C 500 untimed steps come before LAMMPS' time, none before omniMD's.
- In C omniMD writes a frame of positions, velocities, forces and virial every 50 steps, LAMMPS one line. Both are inside
  the times.
- One card and one machine."""
NOT_RUN = [
    'hybrid_e3 at 12,288 atoms: no result within 300 s on 2026-11-16',
    'se_e3 at 98,304 atoms: stopped with a TorchScript error on 2026-11-15',
    "tables of se_e3, alone and in hybrid_e3: they do not reproduce DeePMD-kit's own nets (2026-11-16) and were never a "
    'baseline']
PIPELINE = """DeePMD-kit runs the frozen TensorFlow graph with float64 nets, twice: with a neighbor skin of 0, as the HAP pipeline
does, and with LAMMPS' default skin of 2 angstrom, all else alike. The ratios are those of the row that is faster by the
least, also by the medians, to omniMD's float64 nets.
omniMD's rows with tables, and those in float32, have no counterpart of DeePMD-kit and no ratio.

Also for the README: DeePMD-kit can compress such a graph, which was neither timed nor checked here. So C compares nets
with nets and is not DeePMD-kit's fastest possible setting.

To hold beside its times with a skin of 0, those of the HAP runs on 2026-11-10: 13.6 ms per step at 88 atoms, 15.7 at
169 and 14.6 at 224 (`hap-lammps-rtx4090-2026-11-10.csv`; one model, their own starting structures, 2,000 steps after
100 untimed ones)."""


def table(head, rows):
    return ['| ' + ' | '.join(row) + ' |' for row in (head, ['---'] + ['---:'] * (len(head) - 1), *rows)] + ['']


def listed(lines):
    return [f'- {line}' for line in lines] or ['None.']


def title(slot):
    return f'DeePMD-kit{slot.removeprefix("deepmd")}' if is_deepmd(slot) else f'omniMD, {slot}'


def times(item, slot):
    v = item.get(slot)
    return f'{fmt(v["least"])} / {fmt(v["median"])} / {fmt(v["largest"])} ({v["n"]})' if v else '-'


def clocks(samples, slot, case=None):
    """The median clocks of the samples that count."""
    return [s['card']['mhz_median'] for s in samples if s['slot'] == slot and case in (None, s['case'])
            and s['counts'] and s['card']['mhz_median'] is not None]


def block_table(record, block):
    """Every case of a block and every program, the control and both ratios; in C also of which row of DeePMD-kit."""
    slots = SLOTS[block]
    head = ['Case', *(title(slot) + ', clock in MHz' * is_deepmd(slot) for slot in slots), 'control',
            'DeePMD-kit over omniMD, by the least', 'by the medians', 'more than 5 % apart']
    in_ns = ['new', *filter(is_deepmd, slots)]
    head += ['the ratios are of', *(f'{title(slot)}, ns per day' for slot in in_ns)] if block == 'C' else []
    rows = []
    for case, item in record['summary'].items():
        if item['block'] != block:
            continue
        if not item['measured']:
            rows.append([case, 'not measured'] + [''] * (len(head) - 2))
            continue
        row = [case]
        for slot in slots:
            found = clocks(record['samples'], slot, case)
            row.append(times(item, slot) + (f', {statistics.median(found):,.0f}' if is_deepmd(slot) and found else ''))
        ratio = item.get('deepmd_over_new')
        row += [f'{item["control"]:+.1%}'] + ([f'{ratio["least"]:.1f}', f'{ratio["median"]:.1f}',
                                              'both go into the README' if ratio['both_go_into_the_readme'] else 'no']
                                             if ratio else ['-'] * 3)
        if block == 'C':
            row += [title(ratio['of']) if ratio else '-']
            row += [f'{item[slot]["ns_per_day"]:.1f}' if slot in item else '-' for slot in in_ns]
        rows.append(row)
    return table(head, rows)


def under_the_table(record):
    """What the README says with its table (section 7). The clock is that of block A, by precision: they differ."""
    said = []
    for program, slot in (('omniMD', 'new'), ('DeePMD-kit', 'deepmd')):
        for precision in (F64, F32):
            found = [mhz for tables in ('nets', 'tables')
                     for mhz in clocks(record['samples'], slot, f'se_e2_a 192 {precision} {tables}')]
            said.append(f'{program} in {precision} ' + (f'{statistics.median(found):,.0f} MHz' if found else 'not known'))
    return ['LAMMPS holds the atoms and never rebuilds its neighbor list, but that list reaches out to 8 angstrom.',
            'The machine of Docker is held to no cores, omniMD to the performance cores.',
            f'Median clock of the card with se_e2_a at 192 atoms: {", ".join(said)}.',
            'At 192 atoms most of a DeePMD-kit step does not depend on the number of atoms.']


def change(found):
    return f'{found["change"]:+.1%}, {found["said"]}'


def scatter(v):
    return v['median'] / v['least'] - 1


def then_said(block, again, day):
    """What becomes of a block that does not count (sections 6 and 7)."""
    kept = ('its present HAP sentences with their dates' if block == 'C'
            else f'the table of {day} for that block with its date')
    if again:
        return f'the README keeps {kept} and says that both sessions failed'
    return ('it is run once more, whole, in the next quiet night; if it is not, the README says so and keeps '
            f'{kept}, as after two failed sessions')


def report(record, before):
    """The lines of the report."""
    summary, samples, blocks = record['summary'], record['samples'], record['does_not_count']
    measured = {case: item for case, item in summary.items() if item['measured']}
    then = {case: item for block in ('table', 'bullets') for case, item in before['blocks'][block]['summary'].items()}
    manifest, day, again = record['manifest'], before['started'][:10], record['again']
    files = manifest['files']

    lines = ['# omniMD and DeePMD-kit timed in turn', '',
             f'{record["started"]} to {record.get("ended", "?")}; ended because: {record.get("ended_because", "?")}.', '']
    lines += ['**Its driver was gone before the end (a reboot, the power): made from the session.json of its work directory. '
              'The samples of rounds that were not complete do not count.**', ''] if 'ended' not in record else []
    lines += [f'Second session for block {", ".join(blocks)}, after `{again["record"]}`: the README shows this one, '
              'whatever the first said. ' + (f'**Its manifest is not that of the first; other: {", ".join(again["others"])}.**'
                                             if again['others'] else 'Both were made with one manifest.'), ''] if again else []
    lines += listed(f'block {block} counts' if not why else
                    f'**block {block} does not count: {why}**; {then_said(block, again, day)}' for block, why in blocks.items())
    lines += ['', 'Made with:', '']
    lines += listed([f'new build: commit {manifest["commit"]}, evaluator sha256 {files["new evaluator"]}, '
                     f'engine sha256 {files["new engine"]}',
                     f'old build: evaluator sha256 {files["old evaluator"]}; that of {day} ({before["build"]}): '
                     f'{before["omnimd"]["sha256"]}',
                     f'DeePMD-kit image: {manifest["image"]}', f'driver: {manifest["driver"]}; on {day}: {before["device"]}',
                     f'the watcher looked: {record["looks"]}'])
    if record['looks'] == LOOKS[True]:
        long = {f'{s["slot"]}, {s["case"]}': None for s in samples if s['span'][1] - s['span'][0] > BETWEEN_SECONDS}
        lines += ['', 'Samples longer than 10 s; what came and went within one was not seen:', '', *listed(long)]
    lines += ['', 'Times: least / median / largest (number of samples), ms per evaluation, in C per step.', '',
              FLOAT32, '']
    for block in [block for block in blocks if block != 'C']:
        lines += [f'## {TITLES[block]}', '', *block_table(record, block)]
    if set(blocks) != {'C'}:
        lines += ["Directly under the README's table:", '', *listed(under_the_table(record)), '']

    lines += ['## The new build against the old, by the least', '']
    lines += table(['Case', 'old', 'new', 'the new build is'],
                   [[case, fmt(item['old']['least']), fmt(item['new']['least']), change(item['new_over_old'])]
                    for case, item in measured.items() if 'new_over_old' in item])
    lines += [f'## Old build and DeePMD-kit against {day}, by the least', '',
              'What the day, the driver and the changed protocol do together. Changed are: a container for each case, about '
              '5 s of steps for DeePMD-kit where their number was fixed, a sample thrown away at the head of each slot, and '
              'the watcher.', '']
    rows = []
    for case, item in measured.items():
        if case in then:
            row = [case]
            for now, slot in (('old', 'omnimd'), ('deepmd', 'deepmd')):
                if now in item and slot in then[case]:
                    was, found, beyond = then[case][slot], item[now], item['beyond']
                    if now == 'deepmd':     # omniMD's control says nothing of its scatter
                        beyond = max(beyond, scatter(was), scatter(found))
                    row += [fmt(was['least']), fmt(found['least']), change(compared(found['least'], was['least'], beyond))]
                else:
                    row += ['-'] * 3
            rows.append(row)
    lines += table(['Case', f'old build, {day}', 'now', 'change', f'DeePMD-kit, {day}', 'now', 'change'], rows)
    lines += ['## DeePMD-kit, not run again', '']
    lines += listed([f'{case}: {"out of memory" if s["status"] == "oom" else s["note"]} ({day})'
                     for case, s in once_results(before).items()] + NOT_RUN) + ['']
    if 'C' in blocks:
        lines += [f'## {TITLES["C"]}', '', *block_table(record, 'C'), PIPELINE, '']

    lines += ['## Clocks', '']
    for slot in dict.fromkeys(slot for slots in SLOTS.values() for slot in slots):
        if found := clocks(samples, slot):
            hot = max(s['card']['celsius_max'] or 0 for s in samples if s['slot'] == slot and s['counts'])
            lines.append(f'- {slot}: median clock of a sample {min(found):,.0f} to {max(found):,.0f} MHz, '
                         f'at most {hot} degrees')

    heads = sum(s['head'] for s in samples)
    lines += ['', '## Thrown away', '',
              f'{heads} samples at the head of a slot or of the repeats, as planned. Beside them:', '']
    lines += listed([f'{s["block"]}, round {s["round"]}, {s["slot"]}, {s["case"]}'
                     f'{", a head" if s["head"] else ", a repeat" if s["repeat"] else ""}'
                     f'{", its round was run again" if s.get("run_again") else ""}, {s["at"]}: {"; ".join(s["why"])}'
                     for s in samples if s['why']]
                    + [f'{d["what"]}, {d["at"]}: {"; ".join(d["why"])}' for d in record['disturbed']])
    lines += ['', '## Pauses', '', *listed(f'{p["at"]}: {p["why"]}' for p in record['pauses'])]
    lines += ['', 'Waited for a quiet machine:', '', *listed(f'{w["from"]} to {w.get("to", "the end")}: '
                                                            f'{"; ".join(w["why"]) or "nothing"}' for w in record['waits'])]
    lines += ['', '## Cases not measured', '']
    lines += listed(f'{case}: {item["why"]}' for case, item in summary.items() if not item['measured'])
    lines += ['', '## All starts, the trials included', '', *listed(record['starts'])]
    lines += ['', f'Entries of the driver in the System log that end nothing ("FECS Exception: Logging error"): '
              f'{record["driver_logging_errors"]}.',
              f'Looks without an answer: the card {record["looks_without_answer"]["card"]}, Docker '
              f'{record["looks_without_answer"]["containers"]}. A later answer settled what ran meanwhile, unless none came for '
              '60 s: then the card paused the session and Docker ended it.']
    return lines + ['', '## Not alike', '', NOT_ALIKE]


def main():
    sys.stdout.reconfigure(encoding='utf-8')
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('record', type=Path)
    args = parser.parse_args()
    record, before = (json.loads(path.read_text(encoding='utf-8')) for path in (args.record, OLD_RECORD))
    if 'summary' not in record:
        parser.error('a trial, a dry run, a run without a sample and a session that has not ended show no times')
    others = [label for label, path in SCRIPTS.items() if sha256(path) != record['manifest']['files'].get(label)]
    if others:
        parser.error(f'not what the manifest names: {", ".join(others)}')
    try:
        record = closed(record)
    except ValueError as error:
        parser.error(str(error))
    print('\n'.join(report(record, before)))


if __name__ == '__main__':
    main()
