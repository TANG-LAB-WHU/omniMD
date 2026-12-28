"""provenance.py [--repo DIR] [--toolchain DIR] [--no-limit] [--exe LABEL=FILE ...]: what a run was made with, as JSON.

The commit and whether the checkout has changes, the device and its driver, the versions of the NVRTC and cuBLAS
libraries that the library path finds (the ones the programs would load), rustc, the operating system and processor,
the environment variables that change what runs, and the sha256 of every program named. wt_suites.sh and
same_numbers.py put it at the head of what they record. Nothing is timed and no CUDA context is opened.

The records may be published, so the home directory, which holds the user's name, is written ~ however its path is
spelled (see tidy), and the host's name is not asked for. A name that stands anywhere else, in a branch or in a
variable's value, is not looked for. A thing that cannot be found out is recorded as null, not left out. Untracked files
are named among the changes but are not in the hash of the diff.

A program asked for its version is ended by force after two minutes and its answer is null; --no-limit waits for it.
"""
import argparse
import ctypes
import ctypes.util
import datetime
import hashlib
import json
import os
import pathlib
import platform
import re
import subprocess
import sys

VARIABLES = ('CUDA_PATH', 'CUDA_VISIBLE_DEVICES', 'CARGO_BUILD_JOBS', 'RUSTFLAGS', 'RUST_TEST_THREADS')
limit_s = 120   # for each program asked; None with --no-limit


def tidy(text):
    """`text` with ~ for the home directory, in any letter case, with any run of / and \\ between the names (JSON doubles
    the \\) and with a drive C: also written /c, /mnt/c or /cygdrive/c. A last name that goes on with a letter, a
    digit or _ is another directory. What stands before does not matter: it may be an option, as in -L/c/..."""
    drive, path = os.path.splitdrive(str(pathlib.Path.home()))
    start = ''
    if re.fullmatch('[A-Za-z]:', drive):
        start = rf'(?:{drive}|(?:[\\/]+(?:mnt|cygdrive))?[\\/]+{drive[0]})'
    else:
        path = drive + path
    names = [re.escape(name) for name in re.split(r'[\\/]+', path) if name]
    if not names:
        return text
    return re.sub(start + ''.join(rf'[\\/]+{name}' for name in names) + r'(?!\w)', '~', text, flags=re.IGNORECASE)


def output(command, env=None):
    try:
        run = subprocess.run(command, capture_output=True, text=True, encoding='utf-8', errors='replace', env=env,
                             timeout=limit_s)
    except (OSError, subprocess.TimeoutExpired):
        return None
    return run.stdout.rstrip() if run.returncode == 0 else None


def sha256(path):
    digest = hashlib.sha256()
    with open(path, 'rb') as file:
        for block in iter(lambda: file.read(1 << 20), b''):
            digest.update(block)
    return digest.hexdigest()


def checkout(repo):
    """The commit of `repo`, and of the changes in it their files and the hash of their diff."""
    git = ['git', '-C', str(repo)]
    commit = output([*git, 'rev-parse', 'HEAD'])
    status = output([*git, 'status', '--porcelain'])
    changes = status.splitlines() if status else []
    record = {'commit': commit, 'branch': output([*git, 'rev-parse', '--abbrev-ref', 'HEAD']),
              'dirty': None if status is None else bool(changes)}
    if changes:
        record['changes'] = changes
        record['diff_sha256'] = hashlib.sha256((output([*git, 'diff', 'HEAD']) or '').encode()).hexdigest()
    return record


def library(names):
    """The first of `names` that the library path has, loaded, and where it was found."""
    for name in names:
        try:
            if os.name != 'nt':
                return ctypes.CDLL(name), name
            for directory in os.environ['PATH'].split(os.pathsep):
                path = os.path.join(directory, name)
                if directory and os.path.isfile(path):
                    # With its own directory for the libraries it needs in turn.
                    return ctypes.WinDLL(path, winmode=0x1100), path
        except OSError:
            continue
    return None, None


def cuda():
    record = {'device': None, 'driver': None, 'cuda_of_driver': None}
    smi = output(['nvidia-smi', '--query-gpu=name,driver_version,memory.total', '--format=csv,noheader'])
    if smi:
        record['device'] = [line.split(', ')[0] + ', ' + line.split(', ')[2] for line in smi.splitlines()]
        record['driver'] = smi.splitlines()[0].split(', ')[1]
    driver, _ = library(['nvcuda.dll'] if os.name == 'nt' else ['libcuda.so.1'])
    value = ctypes.c_int()
    if driver and driver.cuDriverGetVersion(ctypes.byref(value)) == 0:
        record['cuda_of_driver'] = f'{value.value // 1000}.{value.value % 1000 // 10}'

    nvrtc, path = library(['nvrtc64_120_0.dll'] if os.name == 'nt' else ['libnvrtc.so', 'libnvrtc.so.12'])
    major, minor = ctypes.c_int(), ctypes.c_int()
    found = nvrtc and nvrtc.nvrtcVersion(ctypes.byref(major), ctypes.byref(minor)) == 0
    record['nvrtc'] = {'version': f'{major.value}.{minor.value}', 'library': path} if found else None

    blas, path = library(['cublas64_12.dll'] if os.name == 'nt' else ['libcublas.so', 'libcublas.so.12'])
    parts = []
    for which in range(3):  # major, minor, patch level
        if blas and blas.cublasGetProperty(which, ctypes.byref(value)) == 0:
            parts.append(value.value)
    record['cublas'] = {'version': '.'.join(map(str, parts)), 'library': path} if len(parts) == 3 else None
    return record


def rustc(toolchain):
    """`rustc -vV` of the isolated toolchain (as windows-env.ps1 lays it out), or of the PATH without one."""
    env = dict(os.environ)
    program = 'rustc'
    if toolchain:
        root = pathlib.Path(toolchain)
        env.update(RUSTUP_HOME=str(root / 'rustup'), CARGO_HOME=str(root / 'cargo'))
        program = str(root / 'cargo' / 'bin' / ('rustc.exe' if os.name == 'nt' else 'rustc'))
    text = output([program, '-vV'], env)
    return text.splitlines() if text else None


def processor():
    if os.name == 'nt':
        import winreg
        with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, r'HARDWARE\DESCRIPTION\System\CentralProcessor\0') as key:
            return winreg.QueryValueEx(key, 'ProcessorNameString')[0].strip()
    try:
        with open('/proc/cpuinfo', encoding='utf-8') as file:
            return next((line.split(':', 1)[1].strip() for line in file if line.startswith('model name')), None)
    except OSError:
        return platform.processor() or None


def describe(repo=None, toolchain=None, programs=None):
    """The whole record. `programs` maps labels to files."""
    names = [name for name in sorted(os.environ) if name.startswith('OMNIMD_') and not name.startswith('OMNIMD_CARGO_')]
    record = {
        'time': datetime.datetime.now().astimezone().isoformat(timespec='seconds'),
        'checkout': checkout(repo) if repo else None,
        'cuda': cuda(),
        'rustc': rustc(toolchain),
        'os': platform.platform(),
        'processor': processor(),
        'environment': {name: os.environ[name] for name in [*VARIABLES, *names] if name in os.environ},
    }
    if programs:
        record['programs'] = {label: {'file': str(path), 'sha256': sha256(path)}
                              for label, path in programs.items()}
    # Over the finished text, so that no field is missed.
    return json.loads(tidy(json.dumps(record, ensure_ascii=False)))


def main():
    global limit_s
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('--repo', default=pathlib.Path(__file__).resolve().parents[3])
    parser.add_argument('--toolchain', default=os.environ.get('OMNIMD_TOOLCHAIN_ROOT'))
    parser.add_argument('--exe', action='append', default=[], metavar='LABEL=FILE')
    parser.add_argument('--no-limit', action='store_true', help='end no program that takes long')
    args = parser.parse_args()
    if args.no_limit:
        limit_s = None
    programs = dict(item.split('=', 1) for item in args.exe)
    sys.stdout.reconfigure(encoding='utf-8')
    print(json.dumps(describe(args.repo, args.toolchain, programs), indent=1))


if __name__ == '__main__':
    main()
