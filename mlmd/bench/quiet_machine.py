"""Is this machine quiet? The readings of `timings_in_turn.py`, and what they mean for a timing.

The first part decides: functions of readings and of time, without a device or a
clock of their own (`test_timings_in_turn.py`). The second part reads, on Windows
only: the last key or mouse, the load of the graphics card by process id, the
processor time of all programs, the card's memory, clocks and temperature, the
driver's events and Docker's containers. A reading that fails is None, and None
is never "quiet".

Nothing here ends a program. `Program` starts one and looks at it, and can do no
more; a question to another program that gets no answer stays open, and is not
asked a second time beside itself.
"""
import ctypes
import os
import re
import statistics
import struct
import subprocess
import time

# Section 5 of the rule, the start. The limits of processors, card and memory are held against ten minutes of the idle
# desktop (`timings_in_turn.py idle`) before the rule is frozen
START_IDLE_S = 15 * 60          # no key or mouse for so long
START_CORES = 0.5               # all other programs together, in processors
START_CARD_PERCENT = 5.0        # and of the card
START_WINDOW_S = 60.0           # both for so long
START_MEMORY_BYTES = 3e9        # of the card in use (the desktop alone held 2.5e9 on 2026-11-22)
# Section 5, while it runs
LOOK_S = 5.0
RUN_CARD_PERCENT = 5.0          # R of the rule: set from the dry run before the freeze, at least 5 and at most 15
RUN_CARD_AT_ONCE = 30.0
LOAD_CORES = 1.0
LOAD_S = 10.0
DOCKER_SILENT_S = 60.0
LEAST_SPAN_S = 1.0              # not in the rule: over less than this a load says nothing
# Section 6
LEAST_MHZ = 2700                # for omniMD only
MOST_CELSIUS = 80
# The card works: from this load on, with its memory at the clock that CUDA work gives it. On 2026-11-22 the idle desktop
# showed loads of 30 % too, at a low clock, but then the memory ran at 405, 810, 5,001 or 10,501 MHz
WORKS_PERCENT, WORKS_MEMORY_MHZ = 20, 10251

WATCHER_MASK = 0xFFFF0000       # the efficiency cores of an i9-14900K, logical processors 16 to 31

GO, UNKNOWN, SPOILT, PAUSE, END = range(5)
LOAD = 'other programs above one core for 10 s'
CARD = 'other programs on the card in one look'


class NoAnswer(Exception):
    """A reading that failed."""


class DriverLost(Exception):
    """The driver of the card is gone."""


# --- decisions ---------------------------------------------------------------------------------
# A look is a dictionary: at, span_s (since the look before), idle_s (since the last key or mouse), cores and card
# (what other programs take, in processors and in percent), containers (names of other people's), clock (True: the card
# told its clock), log (True: the System log was read), each of them None without an answer; docker_silent_s, driver_lost
# (None or why), logging_errors (harmless entries of the driver so far), hap_paused, stop (what the STOP file says, None
# without one).

def trailing(looks, holds):
    """For how many seconds up to the last look every look `holds`."""
    seconds = 0.0
    for look in reversed(looks):
        if not holds(look):
            break
        seconds += look['span_s']
    return seconds


def calm(look):
    return (look['cores'] is not None and look['cores'] < START_CORES
            and look['card'] is not None and look['card'] < START_CARD_PERCENT)


def loaded(looks):
    """For how many seconds up to the last look other programs have taken more than one core."""
    return trailing(looks, lambda look: look['cores'] is not None and look['cores'] > LOAD_CORES)


def may_start(facts, looks):
    """None if all starting conditions hold, otherwise the first that does not."""
    look = looks[-1]
    readings = dict(facts, **{k: look[k] for k in ('idle_s', 'cores', 'card', 'containers', 'clock', 'log')})
    for name, value in readings.items():
        if value is None:
            return f'no answer: {name}'
    if not facts['P3 gone']:
        return 'the supervisor of P3 lives'
    if not look['hap_paused']:
        return 'HAP is not paused'
    if facts['CP2K']:
        return 'CP2K runs'
    if look['containers']:
        return 'a container runs'
    if look['idle_s'] < START_IDLE_S:
        return 'a key or the mouse within the last 15 minutes'
    if trailing(looks, calm) < START_WINDOW_S:
        return 'other programs have not been quiet for a minute'
    if facts['card memory'] >= START_MEMORY_BYTES:
        return 'the memory of the card is in use'
    if facts['game']:
        return 'a game'
    return None


def ends(look):
    """Why the session ends, or None."""
    if look['stop'] is not None:
        return f'the STOP file: {look["stop"] or "it gives no reason"}'
    if look['driver_lost']:
        return f'the driver is lost: {look["driver_lost"]}'
    if look['docker_silent_s'] >= DOCKER_SILENT_S:
        return 'Docker is silent'
    return None


def verdict(looks, began):
    """What the last look means for the sample that runs: one of GO to END, and why. `began` is the time of the look
    at which the starting conditions held, so a key since then is one that came later."""
    look = looks[-1]
    if why := ends(look):
        return END, why
    if not look['hap_paused']:
        return PAUSE, 'HAP goes on'
    # A look that did not count the loads repeats those of the look before; it is no second look at them
    before, now = ([0.0, 0.0] + [one['card'] or 0.0 for one in looks if one['span_s'] > 0])[-2:]
    if now > RUN_CARD_AT_ONCE or min(before, now) > RUN_CARD_PERCENT:
        return PAUSE, 'another program on the card'
    if look['containers']:
        return PAUSE, 'another container'
    if look['idle_s'] is not None and look['idle_s'] < look['at'] - began:
        return PAUSE, 'key or mouse'
    if loaded(looks) >= LOAD_S:         # first, because it takes the most samples
        return SPOILT, LOAD
    missing = [name for name in ('idle_s', 'cores', 'card', 'clock', 'log') if look[name] is None]
    if missing:
        return SPOILT, 'no answer: ' + ', '.join(missing)
    if now > RUN_CARD_PERCENT:
        return SPOILT, CARD
    if look['containers'] is None:
        # Docker has 60 s to answer, so this alone does not count towards the three in a row
        return UNKNOWN, 'no answer: containers'
    return GO, None


def driver_entries(said):
    """(faults, logging errors) among the driver's entries in the System log, given as XML. A "FECS Exception: Logging
    error" also comes when a program of omniMD ends normally; other entries have the same event id, so its text decides."""
    entries = [entry for entry in said.split('</Event>') if '<Event' in entry]
    faults = [entry for entry in entries if 'FECS Exception: Logging error' not in entry]
    return len(faults), len(entries) - len(faults)


def card_faults(readings, omnimd):
    """What the card's clock and temperature say against a sample, and their summary. Readings are (MHz, MHz of the
    memory, load in percent, degrees), or None for one that failed. The clock is a reason for omniMD only: DeePMD-kit
    loads the card by a third at 192 atoms in float32, and the card then runs slower by itself."""
    good = [r for r in readings if r is not None]
    working = [mhz for mhz, memory_mhz, load, _ in good if load >= WORKS_PERCENT and memory_mhz == WORKS_MEMORY_MHZ]
    summary = {'readings': len(readings), 'working': len(working),
               'mhz_median': statistics.median(working) if working else None,
               'celsius_max': max((r[3] for r in good), default=None)}
    faults = []
    if len(good) < len(readings):
        faults.append('no answer: clock and temperature')
    if omnimd and not working:
        faults.append('no reading of the clock while the card worked')
    elif omnimd and summary['mhz_median'] < LEAST_MHZ:
        faults.append(f'median clock under {LEAST_MHZ} MHz')
    if good and summary['celsius_max'] > MOST_CELSIUS:
        faults.append(f'over {MOST_CELSIUS} degrees')
    return faults, summary


# A process is a dictionary: parent, name, created, cpu_s.

def family(processes, root, with_docker=False):
    """The process ids of `root` and of everything below it; with Docker's virtual machine if asked. That machine is
    nobody's child, and only its name tells it."""
    ours, new = {root}, {root}
    while new:
        # A parent's id may have been given to a younger program since
        new = {pid for pid, p in processes.items() if pid not in ours and p['parent'] in new
               and p['created'] >= processes.get(p['parent'], p)['created']}
        ours |= new
    if with_docker:
        ours |= {pid for pid, p in processes.items() if re.match('vmmem|vmwp', p['name'], re.IGNORECASE)}
    return ours


def cores_of_others(before, now, ours, seconds):
    """Processors that the programs not in `ours` kept busy. One that began and ended between the two is not seen."""
    used = 0.0
    for pid, p in now.items():
        if pid and pid not in ours:     # 0 is the idle process
            old = before.get(pid)
            used += p['cpu_s'] - (old['cpu_s'] if old and old['created'] == p['created'] else 0.0)
    return used / seconds


def cores_not_idle(before, now, seconds, processors):
    """Processors that were not idle: also the work of programs that began and ended between the two, but ours too."""
    return processors - (now[0]['cpu_s'] - before[0]['cpu_s']) / seconds


def card_of_others(load, known, ours):
    """(percent, process id): the load of the busiest engine without ours, and who takes most of it. `load` maps
    (process id, engine) to percent; an id that no look knows began and ended since the last one."""
    engines = {}
    for (pid, engine), percent in load.items():
        if pid in known and pid not in ours:
            engines.setdefault(engine, []).append((percent, pid))
    if not engines:
        return 0.0, None
    busiest = max(engines.values(), key=lambda users: sum(percent for percent, _ in users))
    return sum(percent for percent, _ in busiest), max(busiest)[1]


# --- programs ----------------------------------------------------------------------------------

class Clock:
    now = staticmethod(time.monotonic)
    sleep = staticmethod(time.sleep)


def kernel32():
    kernel = ctypes.WinDLL('kernel32', use_last_error=True)
    kernel.GetCurrentProcess.restype = ctypes.c_void_p
    kernel.SetProcessAffinityMask.argtypes = [ctypes.c_void_p, ctypes.c_size_t]
    kernel.GetProcessAffinityMask.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p]
    kernel.GetProcessTimes.argtypes = [ctypes.c_void_p] * 5
    kernel.GetTickCount.restype = kernel.WTSGetActiveConsoleSessionId.restype = ctypes.c_ulong
    return kernel


def hold_to(mask):
    """Holds this process, and what it starts from now on, to the logical processors of `mask`."""
    kernel = kernel32()
    if not kernel.SetProcessAffinityMask(kernel.GetCurrentProcess(), mask):
        raise OSError(f'SetProcessAffinityMask failed ({ctypes.get_last_error()})')


class Program:
    """A program that is started and then only looked at. Its output goes to files: a full pipe would look like a hang."""

    def __init__(self, command, out, err, stdin=None, mask=None):
        self.out, self.err, self.mask = out, err, mask
        with open(stdin or os.devnull, 'rb') as i, open(out, 'wb') as o, open(err, 'wb') as e:
            # A process has the processors of its parent, so the parent goes there until `held` is asked. Nothing after
            # Popen may fail here: the program would run on unknown
            if mask is not None:
                hold_to(mask)
            # Without a window (0x08000000): Ctrl+C or a closed console of the driver must not reach the program
            self._process = subprocess.Popen([str(c) for c in command], stdin=i, stdout=o, stderr=e,
                                             creationflags=0x08000000 if os.name == 'nt' else 0)

    def held(self):
        """Takes this process back to the watcher's processors; whether the program is held to its own."""
        if self.mask is None:
            return True
        hold_to(WATCHER_MASK)
        held, system = ctypes.c_size_t(), ctypes.c_size_t()
        kernel32().GetProcessAffinityMask(int(self._process._handle), ctypes.byref(held), ctypes.byref(system))
        return held.value == self.mask

    def poll(self):
        """The exit code, or None while it runs."""
        return self._process.poll()

    def seconds(self):
        """From its start to its end as Windows recorded them, whenever this is asked after the end."""
        created, ended, kernel, user = (ctypes.c_ulonglong() for _ in range(4))
        if not kernel32().GetProcessTimes(int(self._process._handle), *map(ctypes.byref, (created, ended, kernel, user))):
            raise OSError('GetProcessTimes failed')
        return (ended.value - created.value) / 1e7


class Question:
    """A program asked again and again for its output, never twice at a time."""

    def __init__(self, command, stem, clock, start=Program):
        self.command, self.stem, self.clock, self.start = command, stem, clock, start
        self.program = self.answer = self.since = None

    def collect(self):
        if self.program is not None and (code := self.program.poll()) is not None:
            self.answer = None
            if code == 0:
                with open(self.program.out, encoding='utf-8', errors='replace') as file:
                    self.answer = file.read()
                self.since = None
            self.program = None

    def turn(self):
        """(the last answer or None, seconds for which there has been none); then asks again."""
        self.collect()
        if self.program is None:
            silent = 0.0 if self.since is None else self.clock.now() - self.since
            if self.since is None:
                self.since = self.clock.now()
            self.program = self.start(self.command, f'{self.stem}.out', f'{self.stem}.err')
            return self.answer, silent
        return self.answer, self.clock.now() - self.since

    def now(self, patience_s):
        """The answer to a question asked now. Without one after `patience_s` it stays open and NoAnswer is raised."""
        self.collect()
        self.answer = None
        asked = self.clock.now()
        if self.program is None:
            self.since = asked
            self.program = self.start(self.command, f'{self.stem}.out', f'{self.stem}.err')
        while self.program is not None and self.clock.now() - asked < patience_s:
            self.clock.sleep(0.2)
            self.collect()
        if self.answer is None:
            raise NoAnswer(os.path.basename(self.stem))
        return self.answer


# --- readings (Windows) ------------------------------------------------------------------------

def processes():
    """All processes, from one call that needs no right to open them (SYSTEM_PROCESS_INFORMATION, 64 bit)."""
    query = ctypes.WinDLL('ntdll').NtQuerySystemInformation
    query.argtypes = [ctypes.c_ulong, ctypes.c_void_p, ctypes.c_ulong, ctypes.c_void_p]
    query.restype = ctypes.c_ulong
    size, needed, status = 1 << 20, ctypes.c_ulong(), 0xC0000004
    while status == 0xC0000004:         # the buffer is too small
        buffer = ctypes.create_string_buffer(size)
        status = query(5, buffer, size, ctypes.byref(needed))
        size = max(2 * size, needed.value)
    if status:
        raise NoAnswer(f'NtQuerySystemInformation {status:#x}')
    found, at = {}, 0
    while True:
        step, = struct.unpack_from('<I', buffer, at)
        created, user, kernel = struct.unpack_from('<qqq', buffer, at + 0x20)
        length, name = struct.unpack_from('<H6xQ', buffer, at + 0x38)
        pid, parent = struct.unpack_from('<QQ', buffer, at + 0x50)
        found[pid] = {'parent': parent, 'name': ctypes.wstring_at(name, length // 2) if name else '',
                      'created': created, 'cpu_s': (user + kernel) / 1e7}
        if not step:
            return found
        at += step


def seconds_between(last_ticks, ticks):
    """Both count milliseconds and wrap after 49.7 days. An input a little ahead of the clock has come just now."""
    passed = (ticks - last_ticks) & 0xFFFFFFFF
    return 0.0 if passed >= 0x80000000 else passed / 1e3


def seconds_since_input():
    """Since the last key or mouse of this session. Windows counts no other session's, so elsewhere it would look idle."""
    class LastInput(ctypes.Structure):
        _fields_ = [('size', ctypes.c_uint), ('time', ctypes.c_ulong)]

    kernel, session = kernel32(), ctypes.c_ulong()
    if not kernel.ProcessIdToSessionId(os.getpid(), ctypes.byref(session)):
        raise NoAnswer('ProcessIdToSessionId failed')
    if session.value != kernel.WTSGetActiveConsoleSessionId():
        raise NoAnswer('this program is not in the session of the keyboard')
    last = LastInput(ctypes.sizeof(LastInput), 0)
    if not ctypes.WinDLL('user32').GetLastInputInfo(ctypes.byref(last)):
        raise NoAnswer('GetLastInputInfo failed')
    return seconds_between(last.time, kernel.GetTickCount())


class EngineLoad:
    """The load of every engine of the graphics cards by process id, the mean since the last reading (the counters
    of gpu_busy.ps1, of all engines and not of 3D alone)."""

    class Item(ctypes.Structure):
        _fields_ = [('name', ctypes.c_wchar_p), ('status', ctypes.c_ulong), ('value', ctypes.c_double)]

    def __init__(self):
        self.pdh, self.query, self.counter = ctypes.WinDLL('pdh'), ctypes.c_void_p(), ctypes.c_void_p()
        self.ask('PdhOpenQueryW', None, ctypes.c_size_t(0), ctypes.byref(self.query))
        self.ask('PdhAddEnglishCounterW', self.query, r'\GPU Engine(*)\Utilization Percentage', ctypes.c_size_t(0),
                 ctypes.byref(self.counter))
        self.ask('PdhCollectQueryData', self.query)

    def ask(self, name, *args, allowed=()):
        function = getattr(self.pdh, name)
        function.restype = ctypes.c_ulong
        status = function(*args)
        if status and status not in allowed:
            raise NoAnswer(f'{name} {status:#x}')

    def read(self):
        self.ask('PdhCollectQueryData', self.query)
        size, count, as_double, more = ctypes.c_ulong(0), ctypes.c_ulong(0), 0x200, 0x800007D2
        self.ask('PdhGetFormattedCounterArrayW', self.counter, as_double, ctypes.byref(size), ctypes.byref(count),
                 None, allowed=(more,))
        buffer = ctypes.create_string_buffer(max(size.value, 1))
        self.ask('PdhGetFormattedCounterArrayW', self.counter, as_double, ctypes.byref(size), ctypes.byref(count),
                 buffer)
        items = ctypes.cast(buffer, ctypes.POINTER(self.Item))
        load = {}
        for i in range(count.value):
            # Without a valid status: a program younger than the last reading; the next one has its load
            match = re.match(r'pid_(\d+)_(.+)', items[i].name)
            if match and items[i].status in (0, 1):
                load[int(match[1]), match[2]] = items[i].value
        if not load:
            raise NoAnswer('the counters gave no samples')
        return load


class Card:
    """The card through NVML, the library behind nvidia-smi, without a process of its own."""
    LOST = {9: 'the driver is not loaded', 15: 'the card is lost', 16: 'the card needs a reset',
            18: 'the driver is not that of its library', 999: 'an unknown error'}

    class Memory(ctypes.Structure):
        _fields_ = [('version', ctypes.c_uint), ('total', ctypes.c_ulonglong), ('reserved', ctypes.c_ulonglong),
                    ('free', ctypes.c_ulonglong), ('used', ctypes.c_ulonglong)]

    def __init__(self):
        self.nvml, self.device = ctypes.CDLL('nvml.dll'), ctypes.c_void_p()
        self.ask('nvmlInit_v2')
        self.ask('nvmlDeviceGetHandleByIndex_v2', ctypes.c_uint(0), ctypes.byref(self.device))

    def ask(self, name, *args):
        status = getattr(self.nvml, name)(*args)
        if status in self.LOST:
            raise DriverLost(self.LOST[status])
        if status:
            raise NoAnswer(f'{name} {status}')

    def state(self):
        """(SM clock in MHz, that of the memory, load in percent, degrees)"""
        clock, memory, load, celsius = ctypes.c_uint(), ctypes.c_uint(), (ctypes.c_uint * 2)(), ctypes.c_uint()
        self.ask('nvmlDeviceGetClockInfo', self.device, 1, ctypes.byref(clock))
        self.ask('nvmlDeviceGetClockInfo', self.device, 2, ctypes.byref(memory))
        self.ask('nvmlDeviceGetUtilizationRates', self.device, load)
        self.ask('nvmlDeviceGetTemperature', self.device, 0, ctypes.byref(celsius))
        return clock.value, memory.value, load[0], celsius.value

    def memory(self):
        """Bytes in use, as nvidia-smi counts them (without what the driver reserves)."""
        memory = self.Memory(version=ctypes.sizeof(self.Memory) | 2 << 24)
        self.ask('nvmlDeviceGetMemoryInfo_v2', self.device, ctypes.byref(memory))
        return memory.used

    def driver(self):
        text = ctypes.create_string_buffer(80)
        self.ask('nvmlSystemGetDriverVersion', text, 80)
        return text.value.decode()


class Machine:
    """All readings. `own` begins the names of this session's containers, `stop` is the STOP file, `p3` the folder
    of P3, `locks` the folder of the lanes, where HAP's pause leaves its mark."""

    def __init__(self, work, busy_check, p3, locks, own, clock=Clock):
        hold_to(WATCHER_MASK)
        self.clock, self.own, self.p3, self.locks, self.stop = clock, own, p3, locks, work / 'STOP'
        self.docker = Question(['docker', 'ps', '--format', '{{.Names}}'], str(work / 'docker-ps'), clock)
        self.busy = Question(['powershell', '-NoProfile', '-NonInteractive', '-ExecutionPolicy', 'Bypass', '-File',
                              str(busy_check)], str(work / 'busy-check'), clock)
        # A reset that Windows repairs is seen in the System log only: entries of the driver, and 4101 of Windows itself
        since = time.strftime('%Y-%m-%dT%H:%M:%S.000Z', time.gmtime())
        self.events = Question(['wevtutil', 'qe', 'System', '/f:xml', "/q:*[System[(Provider[@Name='nvlddmkm'] or "
                                "(Provider[@Name='Display'] and EventID=4101)) and "
                                f"TimeCreated[@SystemTime>='{since}']]]"], str(work / 'driver-events'), clock)
        self.card, self.engines = Card(), EngineLoad()
        self.known, self.counted_at = processes(), clock.now()
        self.loads, self.container = {'cores': None, 'card': None, 'card_pid': None}, False

    def count(self, now, alone):
        """The loads of other programs since they were last counted."""
        before, known, seconds, container = self.known, processes(), now - self.counted_at, self.container
        self.known, self.counted_at, self.container = known, now, False
        ours = family(known, os.getpid(), container) | family(before, os.getpid(), container)
        cores = cores_of_others(before, known, ours, seconds)
        if alone:
            own = cores_of_others(before, known, set(known) - ours, seconds)
            cores = max(cores, cores_not_idle(before, known, seconds, os.cpu_count()) - own)
        self.loads['cores'] = cores
        self.loads['card'], self.loads['card_pid'] = card_of_others(self.engines.read(), {**before, **known}, ours)

    def look(self, container=False, alone=False):
        """One look; `container` says whether a container of ours has run since the last, `alone` that no program of ours
        has, so that all work is that of others. The loads are means since they were last counted; after less than a
        second they are not counted anew, for one drawing of the desktop would be a load, and stand as they were."""
        now = self.clock.now()
        look = {'at': now, 'span_s': 0.0, 'stop': self.stopped(), 'driver_lost': None, 'logging_errors': 0, 'idle_s': None,
                'clock': None, 'hap_paused': (self.locks / 'HAP-PAUSED').exists(), 'missing': {}}
        self.container |= container     # also for the look that counts next
        if now - self.counted_at >= LEAST_SPAN_S:
            look['span_s'], self.loads = now - self.counted_at, {'cores': None, 'card': None, 'card_pid': None}
            try:
                self.count(now, alone)
            except Exception as error:  # noqa: BLE001  whatever fails is no answer
                look['missing']['programs'] = repr(error)
        look.update(self.loads)
        try:
            look['idle_s'] = seconds_since_input()
        except Exception as error:  # noqa: BLE001
            look['missing']['input'] = repr(error)
        try:
            self.card.state()
            look['clock'] = True
        except DriverLost as error:
            look['driver_lost'] = str(error)
        except Exception as error:  # noqa: BLE001
            look['missing']['clock'] = repr(error)
        try:
            events, silent = self.events.turn()
        except Exception as error:  # noqa: BLE001
            events, silent = None, 0.0
            look['missing']['log'] = repr(error)
        # An older answer will do: an event stays in the log
        look['log'] = True if events is not None and silent < DOCKER_SILENT_S else None
        if events and events.strip():
            faults, look['logging_errors'] = driver_entries(events)
            if faults:
                look['driver_lost'] = 'an event of the driver in the System log'
            elif not look['logging_errors']:
                look['log'] = None      # not the XML that was asked for
        answer, look['docker_silent_s'] = None, 0.0
        try:
            answer, look['docker_silent_s'] = self.docker.turn()
        except Exception as error:  # noqa: BLE001
            look['missing']['docker'] = repr(error)
            look['docker_silent_s'] = self.clock.now() - self.docker.since
        # An answer older than a look says nothing of now
        fresh = answer is not None and look['docker_silent_s'] < LOOK_S
        look['containers'] = [n for n in answer.split() if not n.startswith(self.own)] if fresh else None
        return look

    def stopped(self):
        """What the STOP file says, None without one."""
        try:
            return self.stop.read_text(encoding='utf-8-sig', errors='replace').strip()
        except FileNotFoundError:
            return None
        except OSError:         # it is being written
            return ''

    def outlived(self):
        """This session's containers that still run though the client of the last one ended; None without an answer."""
        try:
            self.docker.now(patience_s=60)      # this question may have been asked while the client still ran
            return [n for n in self.docker.now(patience_s=60).split() if n.startswith(self.own)]
        except NoAnswer:
            return None

    def state(self):
        """Clocks, load and temperature of the card now, or None."""
        try:
            return self.card.state()
        except Exception:  # noqa: BLE001  a lost driver is found by the next look
            return None

    def name_of(self, pid):
        """For the log on this machine; the record has the process id only."""
        return self.known.get(pid, {}).get('name', '')

    def driver(self):
        return self.card.driver()

    def supervisor_gone(self):
        control = self.p3 / 'ctl'
        if not control.is_dir():
            raise NoAnswer(f'{control} is not there')
        pid = control / 'pid'
        return not pid.exists() or 'python' not in self.name_of(int(pid.read_text().strip())).lower()

    def start_facts(self):
        """What only the start asks for, but for the game check, which costs a PowerShell."""
        questions = {'P3 gone': self.supervisor_gone,
                     'CP2K': lambda: any(p['name'].lower().startswith('cp2k') for p in self.known.values()),
                     'card memory': self.card.memory}
        facts = {}
        for name, question in questions.items():
            try:
                facts[name] = question()
            except Exception:  # noqa: BLE001
                facts[name] = None
        return facts

    def game(self):
        """What gpu_busy.ps1 names, '' for nothing, None without an answer."""
        try:
            return game(self.busy.now(patience_s=60))
        except NoAnswer:
            return None


def game(said):
    """The programs that gpu_busy.ps1 lists; its last line says how many samples it had, and none is no answer."""
    *names, last = said.strip().splitlines() or ['']
    if not re.fullmatch(r'samples [1-9]\d*', last.strip()):
        raise NoAnswer(f'the busy check had no samples: {last}')
    return '; '.join(names)
