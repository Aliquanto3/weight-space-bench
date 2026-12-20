"""Method B results table, scored exactly like the leaderboard test (method A).

Per game: mean over the attempts (each attempt = mean over 1,000 episodes), normalized so that 0 = random play and
1 = the best PPO network trained for 500M steps; overall score = 100 x the median of the three games.

Writes <root>/leaderboard_b.md and leaderboard_b.csv (results/minatar_policy/ by default). Never touches method A's
results or the published leaderboard/.
"""
import csv
import statistics

from ..config import MINATAR_POLICY_RESULTS, load_minatar_config, load_minatar_policy_config, load_models, read_json
from ..minatar.leaderboard import GAME_TITLE, norm
from .task import random_floor, settings_hash


def collect(cfg, pcfg, root=None, models=None):
    base = root or MINATAR_POLICY_RESULTS
    games, n = cfg["task"]["games"], cfg["task"]["attempts"]
    rnd = random_floor(cfg, base)
    ppo = cfg["reference"]["ppo500"]
    h = settings_hash(cfg, pcfg)
    rows = []
    for m in models or load_models():
        mroot = base / m["name"]
        if not mroot.exists():
            continue
        row = {"name": m["name"], "label": m.get("label", m["name"]), "group": m.get("group", ""), "excluded": None,
               "cost": 0.0, "in_tokens": 0, "out_tokens": 0, "replies": 0, "null": 0, "faulty": 0, "steps": 0,
               "effort": set()}
        for g in games:
            vals = []
            for k in range(1, n + 1):
                d = mroot / g / f"attempt_{k}"
                if (d / "invalid.json").exists():
                    row["excluded"] = "used tools (not isolated)"
                row["cost"] += sum(x.get("cost") or 0 for x in read_json(d / "failed_attempts.json") or [])
                r = read_json(d / "response.json")
                if r:
                    row["cost"] += r.get("cost") or 0
                    row["replies"] += 1
                    row["in_tokens"] += int((r.get("usage") or {}).get("prompt_tokens") or 0)
                    row["out_tokens"] += int((r.get("usage") or {}).get("completion_tokens") or 0)
                    row["effort"].add(r.get("effort"))
                s = read_json(d / "score.json")
                if s:
                    vals.append(s["mean"])
                    row["null"] += bool(s.get("null"))
                    row["faulty"] += s.get("faulty_steps") or 0
                    row["steps"] += s.get("steps") or 0
            row[g] = statistics.mean(vals) if len(vals) == n else None
            row[g + "_best"] = max(vals) if vals else None
            if row[g] is None and not row["excluded"]:
                row["excluded"] = f"incomplete ({len(vals)}/{n} attempts scored on {g})"
        if (read_json(mroot / "run.json") or {}).get("settings_hash") != h and not row["excluded"]:
            row["excluded"] = "made with other settings"
        row["effort"] = "/".join(sorted(e for e in row["effort"] if e))
        if not row["excluded"]:
            row["norm"] = {g: norm(row[g], rnd[g]["mean"], ppo[g]) for g in games}
            row["score"] = 100 * statistics.median(row["norm"].values())
        rows.append(row)
    return rows, rnd


def main(root=None, models=None, cfg=None, pcfg=None):
    cfg, pcfg = cfg or load_minatar_config(), pcfg or load_minatar_policy_config()
    base = root or MINATAR_POLICY_RESULTS
    games = cfg["task"]["games"]
    rows, rnd = collect(cfg, pcfg, base, models)
    ranked = sorted([r for r in rows if not r["excluded"]], key=lambda r: -r["score"])
    head = " | ".join(f"{GAME_TITLE[g]} (raw / % PPO)" for g in games)
    out = ["## Method B (fork): Python policies written from scratch", "",
           ("Same games, prompts (output instruction aside), models and scoring as the leaderboard test. Score = "
            "median over the three games of the normalized score (0 = random play, 100 = PPO 500M). Null = attempts "
            "scored as random play (unreadable policy, or over the total time). Faulty steps = calls that failed, "
            "returned an invalid action or ran over time, replaced by a random action."), "",
           f"| # | model | score | {head} | null | faulty steps | API cost | tokens in / out per reply |",
           "|---|---|---|" + "---|" * len(games) + "---|---|---|---|"]
    for i, r in enumerate(ranked, 1):
        cells = " | ".join(f"{r[g]:.1f} / {100 * r['norm'][g]:.0f}%" for g in games)
        per = max(1, r["replies"]) * 1000
        tok = f"{r['in_tokens'] / per:.1f}k / {r['out_tokens'] / per:.1f}k"
        faulty = f"{100 * r['faulty'] / max(1, r['steps']):.2f}%"
        out.append(f"| {i} | {r['label']} | **{r['score']:.1f}** | {cells} | {r['null']} | {faulty} | ${r['cost']:.2f} "
                   f"| {tok} |")
    floor = " | ".join(f"{rnd[g]['mean']:.2f} / 0%" for g in games)
    out.append(f"| | *random play* | *0.0* | {floor} | | | | |")
    excl = [r for r in rows if r["excluded"]]
    if excl:
        out += ["", "Not ranked:", ""] + [f"- {r['label']}: {r['excluded']}" for r in excl]
    md = "\n".join(out) + "\n"
    base.mkdir(parents=True, exist_ok=True)
    (base / "leaderboard_b.md").write_text(md, encoding="utf-8")
    with open(base / "leaderboard_b.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["rank", "model", "lab", "method", "score"]
                   + [f"{g}_{x}" for g in games for x in ("raw", "best", "norm")]
                   + ["null_attempts", "faulty_steps", "policy_steps", "effort", "cost_usd", "replies", "in_tokens",
                      "out_tokens", "excluded"])
        for i, r in enumerate(ranked, 1):
            w.writerow([i, r["label"], r["group"], "B", round(r["score"], 2)]
                       + [v for g in games for v in (round(r[g], 3), round(r[g + "_best"], 3), round(r["norm"][g], 4))]
                       + [r["null"], r["faulty"], r["steps"], r["effort"], round(r["cost"], 4), r["replies"],
                          r["in_tokens"], r["out_tokens"], ""])
        for r in excl:
            w.writerow(["", r["label"], r["group"], "B", ""] + [""] * (3 * len(games))
                       + [r["null"], r["faulty"], r["steps"], r["effort"], round(r["cost"], 4), r["replies"],
                          r["in_tokens"], r["out_tokens"], r["excluded"]])
    print(md)
    return rows
