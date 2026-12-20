"""Runs a model-written policy(obs) in an isolated child process (method B).

The game runs here, in the harness; only the policy runs in the child, so the policy can neither see nor change the
game, the score or the seeds. The child is `python -I` (no PYTHON* variables, no user site, no script directory on the
path), started in an empty temporary directory with a minimal environment (no API key, no user variables). Before it
reads the policy's code it:

- caps its memory (a Windows job object, which also forbids child processes; RLIMIT_AS elsewhere);
- installs an audit hook that cannot be removed and lets through only `exec`, `compile` and first imports of math,
  random and numpy: opening a file, a socket, a process, ctypes, os.* calls, frame inspection, building code or
  function objects by hand... all raise;
- runs the policy with builtins that have no open / eval / exec / compile / input, and an __import__ that accepts
  only math, random and numpy.

The policy is stateless, like method A's network: before every call the policy module's globals and its builtins are
put back as they were after loading, and every episode starts on a fresh load with every module's namespace (math,
random, numpy, sys, os...) put back as it was at start-up, random / numpy.random reseeded and numpy's error state
reset. What remains (documented, not blocked): in-place changes to a mutable object (a list or dict held by the
module, a mutable default argument, an attribute of a class) last until the end of the episode, and so does the
position of the random generators.

This is a guard against accidents in model-written code, not a security boundary against deliberate exploits: numpy
can build an array over any memory address (`__array_interface__`, `as_strided`), which a hostile policy could use to
corrupt the interpreter. The child still holds no secret (its environment is rebuilt from scratch).

Protocol, one line each way, every request carrying a fresh random token that the reply must echo (the policy never
sees it, so anything it writes to the process's stdout is ignored): "C <tok> <n>" + n bytes of code; "E <tok> <seed>"
(new episode); "S <tok> <hex of the packed 600-bit obs>". Replies: "ok <tok> <cpu>", "A <tok> <cpu> <action>",
"X <tok> <cpu> <reason>", where cpu is the child's CPU time for the load or the call. Time limits are in CPU time
of the child (stable under load); a wall-clock limit of 3x + 2 s only catches a policy that hangs, which is then
killed and restarted.
"""
import os
import queue
import secrets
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
import builtins, math, random, warnings
import numpy as np
import numpy.fft, numpy.linalg, numpy.random


def main():
    from time import process_time as cpu
    rd, wr = sys.stdin.buffer, sys.stdout.buffer
    mem = int(sys.argv[1])
    if mem > 0 and sys.platform != "win32":
        try:
            import resource
            resource.setrlimit(resource.RLIMIT_AS, (mem, mem))
        except Exception:
            pass

    class Sink:
        def write(self, s):
            return len(s)

        def flush(self):
            pass

    sys.stdout = sys.stderr = Sink()      # print() in the policy goes nowhere
    warnings.simplefilter("ignore")
    real_import = builtins.__import__

    def guarded_import(name, globals=None, locals=None, fromlist=(), level=0):
        if level or name.split(".")[0] not in ("math", "random", "numpy"):
            raise ImportError(f"import of {name!r} is not allowed (only math, random and numpy)")
        return real_import(name, globals, locals, fromlist, level)

    safe0 = dict(vars(builtins))
    for k in ("open", "eval", "exec", "compile", "input", "breakpoint", "help", "exit", "quit", "__loader__",
              "__spec__"):
        safe0.pop(k, None)
    safe0["__import__"] = guarded_import
    err0 = np.geterr()
    mods0 = dict(sys.modules)
    dicts0 = [(m.__dict__, dict(m.__dict__)) for m in mods0.values() if isinstance(m, type(sys))]

    def put_back(d, saved):
        for k, v in saved.items():
            if d.get(k, put_back) is not v:
                d[k] = v
        if len(d) != len(saved):
            for k in [k for k in d if k not in saved]:
                del d[k]

    def hook(ev, args):
        # constants only: nothing here can be rebound from the policy
        if ev in ("exec", "compile", "builtins.id"):
            return
        if ev == "import" and args[0].split(".")[0] in ("math", "random", "numpy"):
            return
        raise PermissionError("blocked in the sandbox: " + ev)

    def say(*parts):
        wr.write(("\n" + " ".join(parts).replace("\n", " ")[:400] + "\n").encode("utf-8", "replace"))
        wr.flush()

    sys.addaudithook(hook)                # from here on, no file, socket, process or ctypes access
    say("ready")
    code = fn = ns = ns0 = safe = None
    while True:
        line = rd.readline()
        if not line:
            break
        tag, tok, arg = (line.decode("ascii", "replace").rstrip("\n").split(" ", 2) + ["", ""])[:3]
        t = cpu()
        try:
            if tag == "C":
                code = compile(rd.read(int(arg)).decode("utf-8"), "policy.py", "exec")
                say("ok", tok, repr(cpu() - t))
            elif tag == "E":
                put_back(sys.modules, mods0)
                for d, saved in dicts0:
                    put_back(d, saved)
                np.seterr(**err0)
                random.seed(int(arg))
                np.random.seed(int(arg) % 2**32)
                safe = dict(safe0)
                ns = {"__builtins__": safe, "__name__": "policy"}
                fn = None
                t = cpu()
                exec(code, ns)
                fn = ns.get("policy")
                if not callable(fn):
                    raise TypeError("the code defines no function policy(obs)")
                ns0 = dict(ns)
                say("ok", tok, repr(cpu() - t))
            elif tag == "S":
                obs = np.unpackbits(np.frombuffer(bytes.fromhex(arg), np.uint8), count=600).astype(bool)
                obs = obs.reshape(10, 10, 6)
                put_back(ns, ns0)
                put_back(safe, safe0)
                t = cpu()
                a = fn(obs)
                if isinstance(a, (bool, np.bool_)) or not isinstance(a, (int, np.integer)) or not 0 <= a <= 5:
                    raise ValueError(f"policy returned {a!r:.60}, not an int from 0 to 5")
                say("A", tok, repr(cpu() - t), str(int(a)))
            else:
                break
        except BaseException as e:        # noqa: BLE001 - reported to the harness
            dt = cpu() - t
            try:
                msg = type(e).__name__ + ": " + str(e)
            except BaseException:         # noqa: BLE001
                msg = "an exception that cannot be printed"
            say("X", tok, repr(dt), msg)


main()
'''


class PolicyFailure(Exception):
    """The policy cannot be used at all (does not load, or exceeds the attempt's time): the attempt is null."""


class SandboxError(RuntimeError):
    """The harness could not start the sandbox (not the policy's fault): the attempt is left unscored."""


class _Lost(Exception):
    """The child hung or died."""


def hard_limit(cpu_s):
    """Wall-clock time after which a child that owes a reply is killed."""
    return 3.0 * cpu_s + 2.0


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
    k32.CloseHandle.argtypes = [wintypes.HANDLE]
    job = k32.CreateJobObjectW(None, None)
    if not job:
        raise OSError(ctypes.get_last_error(), "CreateJobObjectW")
    info = Ext()
    info.Basic.LimitFlags = 0x100 | 0x2000 | 0x8   # PROCESS_MEMORY | KILL_ON_JOB_CLOSE | ACTIVE_PROCESS
    info.Basic.ActiveProcessLimit = 1
    info.ProcessMemoryLimit = mem_bytes
    if not k32.SetInformationJobObject(job, 9, ctypes.byref(info), ctypes.sizeof(info)) or \
            not k32.AssignProcessToJobObject(job, int(proc._handle)):
        e = OSError(ctypes.get_last_error(), "job object")
        k32.CloseHandle(job)
        raise e
    return job, k32


def _read(stream, q):
    # bounded reads: a policy writing a huge line to fd 1 must not fill the harness's memory; replies are short and
    # always start on a fresh line, so a cut-up foreign line is simply dropped
    for line in iter(lambda: stream.readline(4096), b""):
        if len(line) < 1024:
            q.put(line.decode("utf-8", "replace").rstrip("\r\n"))
    q.put(None)


class Sandbox:
    """One policy in one child process. `episode(seed)` -> CPU seconds of the load; `act(obs)` -> (action or None,
    CPU seconds charged, cause). A failing, invalid or too slow call returns None (the caller plays a random action);
    a hung or dead child is restarted on the same episode seed."""

    def __init__(self, limits, code):
        self.step_s = float(limits["step_timeout_s"])
        self.load_s = float(limits["load_timeout_s"])
        self.mem = int(limits["memory_mb"]) * 2**20
        self.code = code.encode("utf-8")
        self.p = self.job = None
        self.seed = None
        self.restarts = 0
        self.dir = tempfile.mkdtemp(prefix="wsb-policy-")
        try:
            self._start()
        except BaseException:
            self.close()
            raise

    def _start(self):
        env = {"OPENBLAS_NUM_THREADS": "1", "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1"}
        if os.environ.get("SYSTEMROOT"):
            env["SYSTEMROOT"] = os.environ["SYSTEMROOT"]
        exe, paths = sys.executable, []
        if sys.platform == "win32" and getattr(sys, "_base_executable", exe) != exe:
            # a Windows venv's python.exe is a launcher that starts the real interpreter as a second process, which
            # the job object (one process at most) would refuse: start the real one and hand it our site-packages
            exe = sys._base_executable
            paths = [p for p in sys.path if p.lower().rstrip("\\/").endswith("site-packages")]
        try:
            self.p = subprocess.Popen([exe, "-I", "-c", BOOT, str(self.mem), *paths], stdin=subprocess.PIPE,
                                      stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, cwd=self.dir, env=env)
        except OSError as e:
            raise SandboxError(f"cannot start the sandbox ({e})") from None
        if sys.platform == "win32":
            try:
                self.job = _win_job(self.p, self.mem)
            except OSError as e:          # still isolated by the audit hook, only without the memory cap
                print(f"  [sandbox] no job object ({e}); running without a memory cap", flush=True)
        self.q = queue.Queue()
        threading.Thread(target=_read, args=(self.p.stdout, self.q), daemon=True).start()
        deadline = time.monotonic() + 60.0
        while True:
            try:
                line = self.q.get(timeout=max(0.0, deadline - time.monotonic()))
            except queue.Empty:
                raise SandboxError("the sandbox did not start within 60 s") from None
            if line is None:
                raise SandboxError("the sandbox exited while starting")
            if line == "ready":
                break
        try:
            r = self._ask("C", len(self.code), hard_limit(self.load_s), self.code)
        except _Lost as e:
            raise PolicyFailure(f"{e} (reading the code)") from None
        if r[0] != "ok":
            raise PolicyFailure(r[3])

    def _ask(self, tag, arg, wall, payload=b""):
        """-> [tag, token, cpu, rest] of the reply that echoes this request's token; other lines are ignored."""
        tok = secrets.token_hex(8)
        try:
            self.p.stdin.write(f"{tag} {tok} {arg}\n".encode() + payload)
            self.p.stdin.flush()
        except OSError:
            raise _Lost("the sandbox closed") from None
        deadline = time.monotonic() + wall
        while True:
            try:
                line = self.q.get(timeout=max(0.0, deadline - time.monotonic()))
            except queue.Empty:
                raise _Lost("time limit exceeded") from None
            if line is None:
                raise _Lost("the sandbox exited")
            parts = line.split(" ", 3)
            if len(parts) >= 3 and parts[1] == tok:
                return parts + [""] * (4 - len(parts))

    def episode(self, seed):
        """Fresh load of the policy, RNGs seeded with `seed` -> CPU seconds of the load."""
        self.seed = int(seed)
        try:
            r = self._ask("E", self.seed, hard_limit(self.load_s))
        except _Lost as e:
            raise PolicyFailure(f"{e} (load)") from None
        if r[0] != "ok":
            raise PolicyFailure(r[3])
        cpu = float(r[2])
        if cpu > self.load_s:
            raise PolicyFailure(f"time limit exceeded (load: {cpu:.2f} s of CPU)")
        return cpu

    def act(self, obs):
        t0 = time.monotonic()
        try:
            r = self._ask("S", np.packbits(obs.reshape(-1)).tobytes().hex(), hard_limit(self.step_s))
        except _Lost as e:
            used = time.monotonic() - t0
            self._stop()
            self.restarts += 1
            self._start()
            return None, used + self.episode(self.seed), f"{e} (step); restarted"
        cpu = float(r[2])
        if r[0] == "X":
            return None, cpu, r[3]
        if cpu > self.step_s:
            return None, cpu, f"time limit exceeded (step: {cpu:.2f} s of CPU)"
        a = int(r[3])
        if not 0 <= a <= 5:
            return None, cpu, f"invalid action {a}"
        return a, cpu, None

    def _stop(self):
        if self.p is not None:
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
            self.p = None
        if self.job:
            job, k32 = self.job
            k32.CloseHandle(job)
            self.job = None

    def close(self):
        self._stop()
        shutil.rmtree(self.dir, ignore_errors=True)

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()
