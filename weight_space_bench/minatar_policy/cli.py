"""Fork addition, method B: the model writes a Python policy instead of the network's weights.

  python -m weight_space_bench policy run <model|all>   ask + score (results/minatar_policy/<model>; resumes)
  python -m weight_space_bench policy leaderboard       -> results/minatar_policy/leaderboard_b.md / .csv
  python -m weight_space_bench policy prompt <game>     print the method B prompt (no API call)
"""
import argparse

from ..config import load_minatar_config, load_minatar_policy_config, load_models, model_by_name


def main(argv=None):
    ap = argparse.ArgumentParser(prog="weight-space-bench policy", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["run", "leaderboard", "prompt"])
    ap.add_argument("target", nargs="?", default="all", help="a model name from config/models.toml (or all), or a game")
    a = ap.parse_args(argv)
    cfg, pcfg = load_minatar_config(), load_minatar_policy_config()
    from . import leaderboard, task
    if a.cmd == "prompt":
        print(task.prompt(a.target, pcfg))
    elif a.cmd == "run":
        names = [m["name"] for m in load_models()] if a.target == "all" else [model_by_name(a.target)["name"]]
        for n in names:
            task.run_model(model_by_name(n), cfg, pcfg)
    else:
        leaderboard.main()
