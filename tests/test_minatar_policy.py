"""Method B (fork): Python policies. No API call: the OpenRouter client is replaced by a fake with saved replies."""
import copy
import csv
import sys

import pytest

from weight_space_bench.config import load_minatar_config, load_minatar_policy_config, read_json
from weight_space_bench.minatar import edits as E
from weight_space_bench.minatar import play as P
from weight_space_bench.minatar import task as A
from weight_space_bench.minatar_policy import leaderboard as LB
from weight_space_bench.minatar_policy import task as B

LIMITS = {"step_timeout_s": 2.0, "episode_timeout_s": 30.0, "memory_mb": 512}

CONSTANT = "def policy(obs):\n    return 0\n"
FOLLOW_BALL = """import numpy as np


def policy(obs):
    ball, paddle = np.argwhere(obs[:, :, 3]), np.argwhere(obs[:, :, 0])
    if len(ball) == 0 or len(paddle) == 0:
        return 0
    b, p = int(ball[0][1]), int(paddle[0][1])
    return 1 if b < p else 3 if b > p else 0
"""


def reply(code, lang="python"):
    return f"Design: follow the ball.\n\n```{lang}\n{code}```\n"


def fail(code, limits=LIMITS, episodes=2):
    s = B.score(code, "breakout", limits, episodes=episodes, workers=1)
    assert set(s) == {"failure"}, s
    return s["failure"]["cause"]


# ---- prompt and reading the reply

@pytest.mark.parametrize("game", ["breakout", "seaquest", "asterix"])
def test_prompt_keeps_game_and_input_and_swaps_output_instruction(game):
    a, b = A.prompt(game), B.prompt(game, load_minatar_policy_config())
    game_and_input = a[a.index("THE GAME:"):a.index("\nTHE OUTPUT (6 numbers, logits)")]
    channels = next(line for line in a.split("\n") if line.startswith("How the 6 channels"))
    assert game_and_input in b and channels in b
    assert b.startswith("YOUR TASK: write, from scratch, a Python policy function")
    for gone in ("```edits", "THE NETWORK", "HOW TO WRITE THE WEIGHTS", "logits"):
        assert gone not in b
    assert "policy(obs) -> int" in b and "shape (10, 10, 6)" in b
    assert "within 1 s and a whole episode within 60 s" in b
    assert b.rstrip().endswith("return 0                            # the action number\n```")


def test_last_block_reads_the_last_python_block_and_flags_a_cut_reply():
    text = reply("x = 1\n") + "Final:\n" + reply(CONSTANT) + "```edits\nW1[0, 0] = 1\n```\n"
    assert B.last_block(text) == (CONSTANT, False)
    assert B.last_block("```python\ndef policy(obs):\n    ret") == ("def policy(obs):\n    ret", True)
    assert B.last_block("no code here\n```edits\nb3[0] = 1\n```") == (None, False)


# ---- scoring: same episodes as method A, reproducible

def test_constant_policy_scores_like_random_play_and_follow_ball_beats_it():
    const = B.score(CONSTANT, "breakout", LIMITS, episodes=40, workers=1)
    rand = P.score(E.zeros(), "breakout", episodes=40, workers=1)
    follow = B.score(FOLLOW_BALL, "breakout", LIMITS, episodes=40, workers=1)
    assert const["episodes"] == follow["episodes"] == 40
    assert abs(const["mean"] - rand["mean"]) < 0.3          # both ~0.5 on Breakout: the ball is missed at once
    assert const["max"] <= 1.0 and const["mean_length"] < 15
    assert follow["mean"] > const["mean"] + 4                # measured 8.0 on the first 30 seeds
    assert follow["mean_length"] > 5 * const["mean_length"]


def test_score_is_reproducible_and_independent_of_workers():
    one = B.score(FOLLOW_BALL, "breakout", LIMITS, episodes=12, workers=1)
    assert B.score(FOLLOW_BALL, "breakout", LIMITS, episodes=12, workers=1) == one
    assert B.score(FOLLOW_BALL, "breakout", LIMITS, episodes=12, workers=3) == one


def test_policy_rngs_are_seeded_per_episode():
    code = ("import random\nimport numpy as np\n\n\ndef policy(obs):\n"
            "    return random.choice([1, 3]) if np.random.rand() < 0.5 else 0\n")
    a = B.score(code, "breakout", LIMITS, episodes=8, workers=1)
    assert B.score(code, "breakout", LIMITS, episodes=8, workers=2) == a


def test_episode_cut_at_max_steps():
    s = B.score(FOLLOW_BALL, "breakout", LIMITS, episodes=3, max_steps=7, workers=1)
    assert s["mean_length"] <= 7


# ---- the sandbox: hostile, failing, slow or invalid policies are null

def test_open_a_file_fails_and_writes_nothing(tmp_path):
    target = tmp_path / "pwned.txt"
    cause = fail(f"def policy(obs):\n    open({str(target)!r}, 'w').write('x')\n    return 0\n")
    assert cause.startswith("NameError") and "open" in cause
    cause = fail(f"import random\n\ndef policy(obs):\n    random._os.open({str(target)!r}, 0o101)\n    return 0\n")
    assert cause == "PermissionError: blocked in the sandbox: open"   # os.open raises the "open" event
    cause = fail(f"import numpy as np\n\ndef policy(obs):\n    np.save({str(target)!r}, obs)\n    return 0\n")
    assert cause == "PermissionError: blocked in the sandbox: open"
    assert not target.exists() and not (tmp_path / "pwned.txt.npy").exists()


def test_network_and_processes_are_blocked():
    assert fail("import socket\n\ndef policy(obs):\n    return 0\n") == \
        "ImportError: import of 'socket' is not allowed (only math, random and numpy)"
    assert fail("import urllib.request\n\ndef policy(obs):\n    return 0\n").startswith("ImportError")
    assert fail("import random\n\ndef policy(obs):\n    random._os.system('echo hi')\n    return 0\n") == \
        "PermissionError: blocked in the sandbox: os.system"


def test_frame_escape_to_the_harness_globals_is_blocked():
    code = ("def policy(obs):\n    try:\n        1 / 0\n    except ZeroDivisionError as e:\n"
            "        e.__traceback__.tb_frame.f_back.f_globals['sys'].modules['os'].system('echo hi')\n    return 0\n")
    assert fail(code) == "PermissionError: blocked in the sandbox: object.__getattr__"


def test_crash_invalid_action_and_missing_function_are_null():
    assert fail("def policy(obs):\n    return 1 / 0\n") == "ZeroDivisionError: division by zero"
    assert fail("def policy(obs):\n    return 7\n") == "ValueError: policy returned 7, not an int from 0 to 5"
    assert fail("def policy(obs):\n    return '1'\n").startswith("ValueError: policy returned '1'")
    assert fail("def policy(obs):\n    return True\n").startswith("ValueError: policy returned True")
    assert fail("def act(obs):\n    return 0\n") == "TypeError: the code defines no function policy(obs)"
    assert fail("def policy(obs)\n    return 0\n").startswith("SyntaxError")


def test_print_does_not_break_the_protocol():
    s = B.score("def policy(obs):\n    print('hello\\nA 5')\n    return 0\n", "breakout", LIMITS, episodes=3, workers=1)
    assert s == B.score(CONSTANT, "breakout", LIMITS, episodes=3, workers=1)


def test_slow_step_and_slow_episode_hit_the_time_limits():
    lim = {**LIMITS, "step_timeout_s": 0.3}
    assert fail("def policy(obs):\n    while True:\n        pass\n", lim) == "time limit exceeded (step)"
    lim = {**LIMITS, "step_timeout_s": 1.0, "episode_timeout_s": 0.5}
    slow = "def policy(obs):\n    n = 0\n    for i in range(3_000_000):\n        n += i\n    return 3\n"
    assert fail(slow, lim).startswith("time limit exceeded")
    assert fail("x = 0\nwhile True:\n    x += 1\n\ndef policy(obs):\n    return 0\n", lim) == \
        "time limit exceeded (ok)"                           # module-level code counts toward the episode


@pytest.mark.skipif(sys.platform == "darwin", reason="macOS does not enforce RLIMIT_AS")
def test_memory_cap():
    cause = fail("import numpy as np\n\ndef policy(obs):\n    a = np.ones(400_000_000)\n    return 0\n",
                 {**LIMITS, "memory_mb": 256})
    assert cause.startswith("MemoryError")


# ---- the run: method A's client and caching, separate results, null policy = random play

class FakeOpenRouter:
    replies, calls = [], []

    def __init__(self, model_cfg, api_key=None):
        self.m = model_cfg

    def chat(self, messages):
        FakeOpenRouter.calls.append(messages)
        return {"text": FakeOpenRouter.replies.pop(0), "reasoning": None, "audit": {"tool_free": True, "found": []},
                "usage": {"prompt_tokens": 4000, "completion_tokens": 20000}, "cost": 0.25, "effort": "high",
                "max_tokens": 64000, "discarded_not_tool_free": 0, "finish": "stop", "provider": "fake", "s": 0.1}


def test_run_model_caches_replies_scores_null_policies_and_writes_its_own_table(tmp_path, monkeypatch):
    cfg = copy.deepcopy(load_minatar_config())
    cfg["task"].update(games=["breakout"], attempts=2, concurrency=1)
    cfg["eval"].update(episodes=10, workers=1)
    pcfg = load_minatar_policy_config()
    model = {"name": "fake-model", "label": "Fake", "group": "Test", "slug": "test/fake"}
    monkeypatch.setattr(A, "OpenRouter", FakeOpenRouter)
    FakeOpenRouter.calls = []
    FakeOpenRouter.replies = [reply(FOLLOW_BALL),
                              reply("import socket\n\ndef policy(obs):\n    return 0\n")]
    B.run_model(model, cfg, pcfg, root=tmp_path, log=lambda *_: None)

    assert len(FakeOpenRouter.calls) == 2
    sent = FakeOpenRouter.calls[0]
    assert sent[0] == {"role": "system", "content": A.SYSTEM}
    assert sent[1]["content"] == B.prompt("breakout", pcfg)
    d1, d2 = tmp_path / "fake-model" / "breakout" / "attempt_1", tmp_path / "fake-model" / "breakout" / "attempt_2"
    assert (d1 / "prompt.txt").read_text(encoding="utf-8") == B.prompt("breakout", pcfg)
    assert (d1 / "policy.py").read_text(encoding="utf-8") == FOLLOW_BALL
    assert read_json(d1 / "response.json")["cost"] == 0.25
    s1, s2 = read_json(d1 / "score.json"), read_json(d2 / "score.json")
    floor = read_json(tmp_path / "_random" / "scores.json")["breakout"]
    assert s1["null"] is False and s1["mean"] > floor["mean"] + 4
    assert s2["null"] is True and s2["cause"].startswith("ImportError") and s2["failed_seed"] == 0
    assert s2["mean"] == floor["mean"] and s2["episodes"] == 10

    B.run_model(model, cfg, pcfg, root=tmp_path, log=lambda *_: None)   # resume: nothing re-bought, nothing re-scored
    assert len(FakeOpenRouter.calls) == 2 and read_json(d1 / "score.json") == s1

    rows = LB.main(root=tmp_path, models=[model], cfg=cfg, pcfg=pcfg)
    assert rows[0]["excluded"] is None and rows[0]["null"] == 1 and rows[0]["cost"] == 0.5
    with open(tmp_path / "leaderboard_b.csv", newline="", encoding="utf-8") as f:
        row = next(csv.DictReader(f))
    assert row["method"] == "B" and row["null_attempts"] == "1" and row["model"] == "Fake"
    expected = 100 * (((s1["mean"] + s2["mean"]) / 2 - floor["mean"]) / (cfg["reference"]["ppo500"]["breakout"]
                                                                         - floor["mean"]))
    assert float(row["score"]) == pytest.approx(expected, abs=0.01)


def test_run_refuses_results_made_with_other_settings(tmp_path):
    cfg, pcfg = load_minatar_config(), load_minatar_policy_config()
    (tmp_path / "m").mkdir()
    (tmp_path / "m" / "run.json").write_text('{"settings_hash": "other"}', encoding="utf-8")
    with pytest.raises(SystemExit, match="other settings"):
        B.run_model({"name": "m"}, cfg, pcfg, root=tmp_path, log=lambda *_: None)


def test_no_python_block_is_a_null_policy(tmp_path):
    cfg = copy.deepcopy(load_minatar_config())
    cfg["eval"].update(episodes=5, workers=1)
    d = tmp_path / "a"
    d.mkdir()
    (d / "reply.md").write_text("I would move left.\n```edits\nb3[1] = 1\n```\n", encoding="utf-8")
    rnd = {"breakout": {"mean": 0.5, "se": 0.1, "episodes": 5, "max": 1.0, "mean_length": 11.0}}
    s = B.score_attempt(d, "breakout", cfg, load_minatar_policy_config(), rnd)
    assert s == {**rnd["breakout"], "null": True, "cause": "no ```python block in the reply", "failed_seed": None}
    assert read_json(d / "policy.json") == {"block": False, "cut_off": False, "chars": 0, "parser": 1}
    assert not (d / "policy.py").exists()
