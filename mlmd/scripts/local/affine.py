"""affine.py MASK SCRIPT.py|PROGRAM ARGS...: runs a Python script in this process, or another program, with it and
every program it starts held to the logical processors of MASK (Windows only). Timings on a processor with two kinds
of core need it: 0xFFFC is 2 to 15, the performance cores of an i9-14900K but the first."""
import ctypes
import runpy
import subprocess
import sys

if len(sys.argv) < 3:
    raise SystemExit(__doc__)
mask = int(sys.argv[1], 0)
kernel = ctypes.windll.kernel32
kernel.GetCurrentProcess.restype = ctypes.c_void_p
kernel.SetProcessAffinityMask.argtypes = [ctypes.c_void_p, ctypes.c_size_t]
if not kernel.SetProcessAffinityMask(kernel.GetCurrentProcess(), mask):
    raise SystemExit('SetProcessAffinityMask failed')
sys.argv = sys.argv[2:]
if not sys.argv[0].endswith('.py'):
    raise SystemExit(subprocess.run(sys.argv).returncode)
runpy.run_path(sys.argv[0], run_name='__main__')
