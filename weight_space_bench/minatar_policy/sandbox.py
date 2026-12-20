"""Runs a model-written policy(obs) in an isolated child process (method B).

The game runs here, in the harness; only the policy runs in the child, so the policy can neither see nor change the
game, the score or the seeds. The child is `python -I` (no PYTHON* variables, no user site, no script directory on the
path), started in an empty temporary directory with a minimal environment. Before it reads the policy's code it:

- caps its memory (a Windows job object, which also forbids child processes; RLIMIT_AS elsewhere);
- installs an audit hook that cannot be removed and lets through only `exec`, `compile` and first imports of math,
  random and numpy: opening a file, a socket, a process, ctypes, os.* calls, frame inspection... all raise;
- runs the policy with builtins that have no open / eval / exec / compile / input, and an __import__ that accepts
  only math, random and numpy.

Protocol (one line each way): "C <n>" + n bytes of code -> "ok"; "E <seed>" (new episode: seed random and
numpy.random, load the code afresh) -> "ok"; "S <hex of the packed 600-bit obs>" -> "A <action>"; any error ->
"X <reason>". Every wait has a deadline; a late, failing or invalid policy raises PolicyFailure.
"""
import os
import queue
import shutil
import subprocess
import sys
import tempfile
import threading
import time

import numpy as np

BOOT = r'''
import sys
sys.path[:0] = sys.argv[2:]               # the harness's site-packages (Windows: the base interpreter is started)
import builtins, math, random
import numpy as np
import numpy.fft, numpy.linalg, numpy.random
rd, wr = sys.stdin.buffer, sys.stdout.buffer
MEM = int(sys.argv[1])
if MEM > 0 and sys.platform != "win32":
    try:
        import resource
        resource.setrlimit(resource.RLIMIT_AS, (MEM, MEM))
    except Exception:
        pass


class Sink:
    def write(self, s):
        return len(s)

    def flush(self):
        pass


sys.stdout = sys.stderr = Sink()          # print() in the policy must not break the protocol
real_import = builtins.__import__


def guarded_import(name, globals=None, locals=None, fromlist=(), level=0):
    if level or name.split(".")[0] not in ("math", "random", "numpy"):
        raise ImportError(f"import of {name!r} is not allowed (only math, random and numpy)")
    return real_import(name, globals, locals, fromlist, level)


SAFE = dict(vars(builtins))
for k in ("open", "eval", "exec", "compile", "input", "breakpoint", "help", "exit", "quit", "__loader__", "__spec__"):
    SAFE.pop(k, None)
SAFE["__import__"] = guarded_import


def hook(ev, args):
    # constants only: nothing here can be rebound from the policy
    if ev in {"exec", "compile", "code.__new__", "function.__new__", "builtins.id"}:
        return
    if ev == "import" and args[0].split(".")[0] in ("math", "random", "numpy"):
        return
    raise PermissionError("blocked in the sandbox: " + ev)


def say(s):
    wr.write((s.replace("\n", " ")[:300] + "\n").encode("utf-8", "replace"))
    wr.flush()


def err(e):
    say("X " + type(e).__name__ + ": " + str(e))


sys.addaudithook(hook)                    # from here on, no file, socket, process or ctypes access
say("ready")
code, fn = None, None
while True:
    line = rd.readline()
    if not line:
        break
    tag, _, arg = line.decode().rstrip("\n").partition(" ")
    try:
        if tag == "C":
            src = rd.read(int(arg)).decode("utf-8")
            code = compile(src, "policy.py", "exec")
            say("ok")
        elif tag == "E":
            random.seed(int(arg))
            np.random.seed(int(arg) % 2**32)
            ns = {"__builtins__": SAFE, "__name__": "policy"}
            exec(code, ns)
            fn = ns.get("policy")
            if not callable(fn):
                raise TypeError("the code defines no function policy(obs)")
            say("ok")
        elif tag == "S":
            obs = np.unpackbits(np.frombuffer(bytes.fromhex(arg), np.uint8), count=600).astype(bool).reshape(10, 10, 6)
            a = fn(obs)
            if isinstance(a, (bool, np.bool_)) or not isinstance(a, (int, np.integer)) or not 0 <= int(a) <= 5:
                raise ValueError(f"policy returned {a!r:.60}, not an int from 0 to 5")
            say("A " + str(int(a)))
        else:
            break
    except BaseException as e:            # noqa: BLE001 - reported to the harness, which ends the episode stream
        err(e)
'''


class PolicyFailure(Exception):
    pass


def _win_job(proc, mem_bytes):
    """Windows job object: per-process memory cap, no child processes, killed when the harness closes the job."""
    import ctypes
    from ctypes import wintypes

    class IO(ctypes.Structure):
        _fields_ = [(n, ctypes.c_ulonglong) for n in ("r", "w", "o", "rb", "wb", "ob")]

    class Basic(ctypes.Structure):
        _fields_ = [("PerProcessUserTimeLimit", ctypes.c_int64), ("PerJobUserTimeLimit", ctypes.c_int64),
                    ("LimitFlags", wintypes.DWORD), ("MinimumWorkingSetSize", ctypes.c_size_t),
                    ("MaximumWorkingSetSize", ctypes.c_size_t), ("ActiveProcessLimit", wintypes.DWORD),
                    ("Affinity", ctypes.c_size_t), ("PriorityClass", wintypes.DWORD),
                    ("SchedulingClass", wintypes.DWORD)]

    class Ext(ctypes.Structure):
        _fields_ = [("Basic", Basic), ("Io", IO), ("ProcessMemoryLimit", ctypes.c_size_t),
                    ("JobMemoryLimit", ctypes.c_size_t), ("PeakProcessMemoryUsed", ctypes.c_size_t),
                    ("PeakJobMemoryUsed", ctypes.c_size_t)]

    k32 = ctypes.WinDLL("kernel32", use_last_error=True)
    k32.CreateJobObjectW.restype = wintypes.HANDLE
    k32.SetInformationJobObject.argtypes = [wintypes.HANDLE, ctypes.c_int, ctypes.c_void_p, wintypes.DWORD]
    k32.AssignProcessToJobObject.argtypes = [wintypes.HANDLE, wintypes.HANDLE]
    job = k32.CreateJobObjectW(None, None)
    if not job:
        raise OSError(ctypes.get_last_error(), "CreateJobObjectW")
    info = Ext()
    info.Basic.LimitFlags = 0x100 | 0x2000 | 0x8   # PROCESS_MEMORY | KILL_ON_JOB_CLOSE | ACTIVE_PROCESS
    info.Basic.ActiveProcessLimit = 1
    info.ProcessMemoryLimit = mem_bytes
    if not k32.SetInformationJobObject(job, 9, ctypes.byref(info), ctypes.sizeof(info)):
        raise OSError(ctypes.get_last_error(), "SetInformationJobObject")
    if not k32.AssignProcessToJobObject(job, int(proc._handle)):
        raise OSError(ctypes.get_last_error(), "AssignProcessToJobObject")
    return job, k32


class Sandbox:
    def __init__(self, limits):
        self.step_s = float(limits["step_timeout_s"])
        self.mem = int(limits["memory_mb"]) * 2**20
        self.dir = tempfile.mkdtemp(prefix="wsb-policy-")
        env = {"OPENBLAS_NUM_THREADS": "1", "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1"}
        if os.environ.get("SYSTEMROOT"):
            env["SYSTEMROOT"] = os.environ["SYSTEMROOT"]
        exe, paths = sys.executable, []
        if sys.platform == "win32" and getattr(sys, "_base_executable", exe) != exe:
            # a Windows venv's python.exe is a launcher that starts the real interpreter as a second process, which
            # the job object (one process at most) would refuse: start the real one and hand it our site-packages
            exe = sys._base_executable
            paths = [p for p in sys.path if p.lower().rstrip("\\/").endswith("site-packages")]
        self.p = subprocess.Popen([exe, "-I", "-c", BOOT, str(self.mem), *paths], stdin=subprocess.PIPE,
                                  stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, cwd=self.dir, env=env)
        self.job = None
        if sys.platform == "win32":
            try:
                self.job = _win_job(self.p, self.mem)
            except OSError as e:          # still isolated by the audit hook, only without the memory cap
                print(f"  [sandbox] no job object ({e}); running without a memory cap", flush=True)
        self.q = queue.Queue()
        threading.Thread(target=self._read, daemon=True).start()
        self._expect("ready", time.monotonic() + max(60.0, self.step_s))

    def _read(self):
        for line in self.p.stdout:
            self.q.put(line.decode("utf-8", "replace").rstrip("\n"))
        self.q.put(None)

    def _send(self, data):
        try:
            self.p.stdin.write(data)
            self.p.stdin.flush()
        except OSError as e:
            raise PolicyFailure(f"sandbox closed ({e})") from None

    def _get(self, deadline, what):
        try:
            line = self.q.get(timeout=max(0.0, deadline - time.monotonic()))
        except queue.Empty:
            raise PolicyFailure(f"time limit exceeded ({what})") from None
        if line is None:
            raise PolicyFailure(f"sandbox exited ({what})")
        if line.startswith("X "):
            raise PolicyFailure(line[2:])
        return line

    def _expect(self, want, deadline):
        line = self._get(deadline, want)
        if line != want:
            raise PolicyFailure(f"unexpected reply {line[:80]!r}")

    def load(self, code):
        data = code.encode("utf-8")
        self._send(f"C {len(data)}\n".encode() + data)
        self._expect("ok", time.monotonic() + 30.0)

    def episode(self, seed, deadline):
        """Seed the policy's RNGs and load its code afresh; the load counts toward the episode's time."""
        self._send(f"E {int(seed)}\n".encode())
        self._expect("ok", deadline)

    def act(self, obs, deadline):
        self._send(b"S " + np.packbits(obs.reshape(-1)).tobytes().hex().encode() + b"\n")
        line = self._get(min(deadline, time.monotonic() + self.step_s), "step")
        if not line.startswith("A "):
            raise PolicyFailure(f"unexpected reply {line[:80]!r}")
        a = int(line[2:])
        if not 0 <= a <= 5:
            raise PolicyFailure(f"invalid action {a}")
        return a

    def close(self):
        try:
            self.p.kill()
            self.p.wait(10)
        except Exception:  # noqa: BLE001 - best effort cleanup
            pass
        for f in (self.p.stdin, self.p.stdout):
            try:
                f.close()
            except Exception:  # noqa: BLE001
                pass
        if self.job:
            job, k32 = self.job
            k32.CloseHandle(job)
            self.job = None
        shutil.rmtree(self.dir, ignore_errors=True)

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()
