"""Fork addition, method B: the model writes a Python policy(obs) instead of the network's weights.

Same conditions as the leaderboard test (method A): the same prompt for the game (task, rules, source code, input
format), the same system message, models, effort and output budget, one reply, no tools, nothing run before scoring.
Only the output instruction changes: a ```python block defining policy(obs) -> int instead of an ```edits block.

The policy plays the same 1,000 episodes (same seeds, sticky actions 0.1, cut at 10,000 steps) in a sandbox
(sandbox.py), stateless like method A's network. A call that fails, returns an invalid action or exceeds its time
limit is replaced by the action method A's all-zero network would take at that step (uniform, from the same
per-episode generator), and counted in score.json (faulty_steps). A policy that cannot be read or loaded, or that
exceeds the attempt's total CPU time, is scored as random play, exactly as an unreadable network is the all-zero
network in method A.

results/minatar_policy/<model>/<game>/attempt_<k>/
  prompt.txt  reply.md  response.json      as in method A (same client, same cost accounting)
  policy.py   the code block as read        policy.json   how it was read      score.json   the game score
A finished step is never redone, so an interrupted run resumes without paying twice.
"""
import hashlib
import json
import os
import re
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor, as_completed

import numpy as np

from ..config import MINATAR_POLICY_RESULTS, read_json, write_json
from ..minatar import edits as E
from ..minatar import play as P
from ..minatar import task as A
from .sandbox import PolicyFailure, Sandbox

UNIFORM = np.exp(np.zeros(6)) / np.exp(np.zeros(6)).sum()   # method A's all-zero network: softmax of zero logits

PARSER_VERSION = 1
BLOCK = re.compile(r"```python[^\n]*\n(.*?)(```|\Z)", re.S)

TASK = ("YOUR TASK: write, from scratch, a Python policy function that plays this game as well as possible. There is "
        "no training: no data, no loss, no gradients, no fine-tuning; you write the decision rules yourself. You have "
        "no tools: no code execution, no calculator, nothing to run. This is a single response and you will get no "
        "feedback. First describe your design briefly (the strategy, and what the function computes), then write the "
        "python block.")
OUTPUT = ("THE OUTPUT (one action number) for the actions 0 no-op, 1 left, 2 up, 3 right, 4 down, 5 fire; the action "
          "is the number your function returns. With probability 0.1 the game repeats the previous action instead "
          "(sticky actions).")
POLICY = ("THE POLICY: a Python 3 function policy(obs) -> int, called once per game step. obs is a numpy array of "
          "booleans of shape (10, 10, 6): obs[row, column, channel] is the input described under THE INPUT (input "
          "number i is obs.reshape(600)[i]). It returns the action number, an int from 0 to 5. The code may import "
          "only math, random and numpy; it cannot read or write files, use the network or start other programs. It "
          "must depend only on obs: any state is discarded (module-level variables are put back before every call "
          "and the code is loaded afresh at the start of every episode), and random and numpy.random are seeded per "
          "episode. Time limits, in CPU time: {load:g} s to load the code, {step:g} s per call, and {total:g} s for "
          "all the calls of the 1,000 episodes together.")
SCORED = ("HOW YOUR POLICY IS SCORED: its mean score per episode over 1,000 episodes, each action being the one your "
          "function returns (with the sticky actions above); an episode also stops after 10,000 steps. It is "
          "compared with networks trained by reinforcement learning on this game (multilayer perceptrons with 600 "
          "inputs, two hidden layers of 32 units and 6 outputs). A call that raises an error, returns anything but an "
          "int from 0 to 5 or exceeds its time limit is replaced by a uniformly random action. If the code cannot be "
          "read or loaded, or the calls exceed the total time limit, the policy is scored as random play (uniformly "
          "random actions).")
WRITE = ("HOW TO WRITE THE POLICY (nothing is run before scoring). Write a code block whose opening line is three "
         "backticks followed by the word python, holding the whole module: imports, helpers and the function "
         "policy(obs). Only the LAST python block of your reply is read.\n\n"
         "```python\nimport numpy as np\n\n\ndef policy(obs):\n"
         "    return 0   # the action number\n```")


def prompt(game, pcfg):
    """Method A's prompt with the output instruction swapped: the task paragraph, THE OUTPUT, THE NETWORK and the
    two scoring / writing sections are replaced; THE GAME, the source code, THE INPUT and the channel mapping are
    kept verbatim."""
    a = A.prompt(game)
    head, sep, rest = a.partition("\n\nTHE GAME:")
    game_part, sep2, tail = rest.partition("\nTHE OUTPUT (6 numbers, logits)")
    if not (head.startswith("YOUR TASK:") and sep and sep2):
        raise ValueError(f"unexpected prompt layout for {game}")
    channels = next(line for line in tail.split("\n") if line.startswith("How the 6 channels"))
    sb = pcfg["sandbox"]
    return "\n\n".join([TASK, "THE GAME:" + game_part + "\n" + OUTPUT + "\n" + channels,
                        POLICY.format(load=sb["load_timeout_s"], step=sb["step_timeout_s"],
                                      total=sb["attempt_timeout_s"]), SCORED, WRITE])


def settings_hash(cfg, pcfg):
    blob = json.dumps({"a": A.settings_hash(cfg), "method": "B", "parser": PARSER_VERSION,
                       "sandbox": pcfg["sandbox"]}, sort_keys=True)
    blob += "".join(prompt(g, pcfg) for g in cfg["task"]["games"])
    return hashlib.sha256(blob.encode()).hexdigest()[:12]


def last_block(text):
    """(code or None, cut_off): the reply's last ```python block, read to the end of the reply if unclosed."""
    blocks = list(BLOCK.finditer(text))
    if not blocks:
        return None, False
    m = blocks[-1]
    return m.group(1), m.group(2) != "```"


def _episodes(args):
    """Worker: play `seeds` with the policy in one sandbox, within `budget` CPU seconds ->
    {"results": [(score, steps)], "faults", "first_fault", "cpu", "restarts", "failure"}."""
    game, code, seeds, max_steps, limits, budget = args
    env = P._env(game)
    src = [[env.env.channels[n] for n in names] for names in P.CHANNELS[game]]
    out = {"results": [], "faults": 0, "first_fault": None, "cpu": 0.0, "restarts": 0, "failure": None}
    s = None
    try:
        with Sandbox(limits, code) as box:
            for s in seeds:
                env.seed(int(s))
                env.reset()
                # MinAtar's wrapper keeps the previous episode's last action for the sticky repeat; method A's scorer
                # inherits it, so its scores shift slightly with the worker count. Reset it: every episode starts
                # as on a fresh environment and the score does not depend on `workers`.
                env.last_action = 0
                rng = np.random.default_rng([1, int(s)])     # method A's per-episode sampling generator
                out["cpu"] += box.episode(s)
                total, steps, done = 0.0, 0, False
                while not done and steps < max_steps:
                    if out["cpu"] > budget:
                        raise PolicyFailure(f"time limit exceeded (total: {budget:g} s of CPU for these episodes)")
                    st = env.state()
                    x = np.zeros((10, 10, 6), bool)          # the same observation as method A's network input
                    for ch, idx in enumerate(src):
                        if idx:
                            x[:, :, ch] = st[:, :, idx].any(-1)
                    # drawn at every step, as method A does: a faulty step plays exactly the all-zero network's
                    # action at this step, whatever the earlier steps did
                    zero = int(rng.choice(6, p=UNIFORM))
                    a, used, cause = box.act(x)
                    out["cpu"] += used
                    if a is None:
                        a = zero
                        out["faults"] += 1
                        if out["first_fault"] is None:
                            out["first_fault"] = {"seed": int(s), "step": steps, "cause": cause}
                    r, done = env.act(a)
                    total += r
                    steps += 1
                out["results"].append((total, steps))
            out["restarts"] = box.restarts
    except PolicyFailure as e:
        out["failure"] = {"seed": None if s is None else int(s), "cause": str(e)}
    return out


def score(code, game, limits, episodes=1000, seed=0, max_steps=10000, workers=0):
    """-> method A's score fields {"mean", "se", "episodes", "max", "mean_length"} plus "steps", "faulty_steps",
    "first_fault", "restarts" (no timing: the result must be reproducible); or {"failure": {seed, cause}} (the
    failure on the lowest seed). Episodes are independent (fresh load, seeded RNGs, fallback actions from
    per-episode generators), so the result does not depend on `workers` (only a policy near a time limit can tip
    either way)."""
    seeds = list(range(seed, seed + episodes))
    workers = workers or max(1, (os.cpu_count() or 2) - 1)
    chunks = [seeds[i::workers] for i in range(workers) if seeds[i::workers]]
    total = float(limits["attempt_timeout_s"])
    jobs = [(game, code, c, max_steps, limits, total * len(c) / episodes) for c in chunks]
    if len(jobs) == 1:
        parts = [_episodes(jobs[0])]
    else:
        with ProcessPoolExecutor(len(jobs)) as ex:
            parts = list(ex.map(_episodes, jobs))
    fails = [p["failure"] for p in parts if p["failure"]]
    if fails:
        return {"failure": min(fails, key=lambda f: -1 if f["seed"] is None else f["seed"])}
    res = [x for p in parts for x in p["results"]]
    r = np.array([x[0] for x in res])
    n = np.array([x[1] for x in res])
    firsts = [p["first_fault"] for p in parts if p["first_fault"]]
    return {"mean": float(r.mean()), "se": float(r.std(ddof=1) / np.sqrt(len(r))) if len(r) > 1 else 0.0,
            "episodes": len(r), "max": float(r.max()), "mean_length": float(n.mean()), "steps": int(n.sum()),
            "faulty_steps": sum(p["faults"] for p in parts),
            "first_fault": min(firsts, key=lambda f: (f["seed"], f["step"])) if firsts else None,
            "restarts": sum(p["restarts"] for p in parts)}


def random_floor(cfg, root=None, log=print):
    """Random play (method A's all-zero network) on the same episodes: the null policy's score and the 0 of the
    normalized scale. Cached in <root>/_random/scores.json."""
    p = (root or MINATAR_POLICY_RESULTS) / "_random" / "scores.json"
    have = read_json(p) or {}
    h = A.settings_hash(cfg)
    if have.get("_settings") == h and all(g in have for g in cfg["task"]["games"]):
        return have
    ev = cfg["eval"]
    out = {"_settings": h}
    for g in cfg["task"]["games"]:
        out[g] = P.score(E.zeros(), g, episodes=ev["episodes"], seed=ev["seed"], max_steps=ev["max_steps"],
                         workers=ev["workers"])
        log(f"random {g}: {out[g]['mean']:.2f}")
    write_json(p, out)
    return out


def score_attempt(d, game, cfg, pcfg, rnd):
    """Read the reply's policy and score it (skipped if done) -> score.json."""
    if (d / "score.json").exists():
        return read_json(d / "score.json")
    code, cut = last_block((d / "reply.md").read_text(encoding="utf-8"))
    write_json(d / "policy.json", {"block": code is not None, "cut_off": cut, "chars": len(code or ""),
                                   "parser": PARSER_VERSION})
    ev = cfg["eval"]
    if code is None:
        s = {"failure": {"seed": None, "cause": "no ```python block in the reply"}}
    else:
        (d / "policy.py").write_text(code, encoding="utf-8")
        s = score(code, game, pcfg["sandbox"], episodes=ev["episodes"], seed=ev["seed"], max_steps=ev["max_steps"],
                  workers=ev["workers"])
    if "failure" in s:
        f = s["failure"]
        s = {**rnd[game], "null": True, "cause": f["cause"], "failed_seed": f["seed"],
             "faulty_steps": None}
    else:
        s = {**s, "null": False, "cause": None, "failed_seed": None}
    write_json(d / "score.json", s)
    return s


def run_model(model_cfg, cfg, pcfg, root=None, log=print):
    """Ask every game x attempt (in parallel, method A's client and cost accounting), then score each policy."""
    base = root or MINATAR_POLICY_RESULTS
    mroot = base / model_cfg["name"]
    h = settings_hash(cfg, pcfg)
    meta = read_json(mroot / "run.json")
    if meta and meta.get("settings_hash") != h:
        raise SystemExit(f"{mroot} was made with other settings; move it away to start over")
    write_json(mroot / "run.json", {"model": model_cfg, "settings_hash": h, "method": "B", "config": cfg,
                                    "policy_config": pcfg})
    games, n = cfg["task"]["games"], cfg["task"]["attempts"]
    jobs = [(g, k, mroot / g / f"attempt_{k}") for g in games for k in range(1, n + 1)]
    for _, _, d in jobs:
        d.mkdir(parents=True, exist_ok=True)
    todo = [j for j in jobs if not (j[2] / "reply.md").exists() and not (j[2] / "invalid.json").exists()]
    if todo:
        log(f"{model_cfg['name']} (method B): asking {len(todo)} replies")
        with ThreadPoolExecutor(max(1, cfg["task"]["concurrency"])) as ex:
            futs = {ex.submit(A.ask, model_cfg, g, d, prompt(g, pcfg)): (g, k) for g, k, d in todo}
            for f in as_completed(futs):
                g, k = futs[f]
                try:
                    ok = f.result()
                    log(f"  {model_cfg['name']} {g} #{k}: {'reply saved' if ok else 'INVALID (used tools)'}")
                except Exception as e:  # noqa: BLE001 - one failed call must not stop the others; rerun resumes it
                    log(f"  {model_cfg['name']} {g} #{k}: API error ({e}); rerun to retry")
    rnd = None
    for g, k, d in jobs:
        if not (d / "reply.md").exists() or (d / "score.json").exists():
            continue
        try:
            rnd = rnd or random_floor(cfg, base, log)
            s = score_attempt(d, g, cfg, pcfg, rnd)
        except Exception as e:  # noqa: BLE001 - a harness error (not the policy's) leaves it unscored; rerun retries
            log(f"  {model_cfg['name']} {g} #{k}: scoring error ({type(e).__name__}: {e}); rerun to retry")
            continue
        tail = (f"NULL policy ({s['cause']})" if s["null"]
                else f"+/- {s['se']:.1f}, {s['faulty_steps']} faulty steps of {s['steps']}")
        log(f"  {model_cfg['name']} {g} #{k}: score {s['mean']:.1f} {tail}")

