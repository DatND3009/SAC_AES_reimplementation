"""Summarize the downloaded HalfCheetah/Hopper experiments using only Python's stdlib."""

import csv
import json
import math
from itertools import product
from pathlib import Path


ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "sac_aes_project" / "results"
OUTPUT = ROOT / "statistics_output"
ENVS = {"halfcheetah": "HalfCheetah-v4", "hopper": "Hopper-v4"}
MODES = ("steady", "abrupt", "linear", "periodic", "mixed")
VARIANTS = ("sac", "sac_aes")


def recovery(points, horizon, fraction):
    """Delays from each change to the first observed return >= its pre-change level."""
    changes = [round(horizon * j * fraction) for j in range(1, math.ceil(1 / fraction))
               if j * fraction < 1 - 1e-10]
    delays = []
    for change, stop in zip(changes, changes[1:] + [horizon + 1]):
        reference = next(value for step, value in reversed(points) if step < change)
        delay = next((step - change for step, value in points
                      if change <= step < stop and value >= reference), None)
        delays.append(delay)
    percent = 100 * sum(delays) / horizon if None not in delays else None
    return percent, delays


def read_run(directory):
    env, drift, variant, seed_dir = directory.relative_to(RESULTS).parts
    args = json.loads((directory / "run.json").read_text(encoding="utf-8-sig"))["args"]
    seed = args["seed"]
    if (args["env_id"], args["drift_pattern"], args["use_aes"], f"seed_{seed}") != (
            ENVS[env], drift, variant == "sac_aes", seed_dir):
        raise ValueError(f"Run metadata does not match {directory}")
    horizon = args["total_timesteps"]
    with (directory / "evaluations.jsonl").open(encoding="utf-8-sig") as file:
        records = [json.loads(line) for line in file if line.strip()]
    points = [(r["step"], r["return"]) for r in records]
    expected = [*range(0, horizon, args["eval_frequency"]), horizon]
    if [step for step, _ in points] != expected or not all(math.isfinite(v) for _, v in points):
        raise ValueError(f"Incomplete or invalid evaluation curve in {directory}")
    auc = sum((b - a) * (x + y) / 2 for (a, x), (b, y) in zip(points, points[1:]))
    saved = json.loads((directory / "summary.json").read_text(encoding="utf-8-sig"))["auc"]
    if not math.isclose(auc, saved, rel_tol=1e-9, abs_tol=1e-7):
        raise ValueError(f"Recomputed AUC differs from summary.json in {directory}")
    rec, delays = recovery(points, horizon, args["drift_fraction"]) if drift == "abrupt" else (None, [])
    return dict(env=env, drift=drift, variant=variant, seed=seed, steps=horizon,
                evaluations=len(points), final_return=points[-1][1], auc=auc,
                recovery_pct=rec, censored_changes=delays.count(None),
                recovery_steps=json.dumps(delays) if delays else "")


def write_csv(name, rows):
    with (OUTPUT / name).open("w", newline="", encoding="utf-8-sig") as file:
        writer = csv.DictWriter(file, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def main():
    runs = [read_run(p) for p in sorted(RESULTS.glob("*/*/*/seed_*")) if p.is_dir()]
    if not runs:
        raise SystemExit(f"No runs in {RESULTS}")
    seeds = sorted({r["seed"] for r in runs})
    by_key = {(r["env"], r["drift"], r["variant"], r["seed"]): r for r in runs}
    keys = list(product(ENVS, MODES, VARIANTS, seeds))
    if set(keys) != by_key.keys() or len({r["steps"] for r in runs}) != 1:
        raise ValueError(f"Expected matched runs at one horizon. Missing: {set(keys) - by_key.keys()}")
    for env, drift, variant, seed in keys:
        row = by_key[env, drift, variant, seed]
        reference = by_key[env, "steady", "sac", seed]["auc"]
        steady = by_key[env, "steady", variant, seed]["auc"]
        row.update(reference_auc=reference, paired_steady_auc=steady,
                   nauc=row["auc"] / reference, drop_ratio=1 - row["auc"] / steady)
    OUTPUT.mkdir(exist_ok=True)
    write_csv("runs.csv", [by_key[k] for k in keys])
    for env in ENVS:
        comparisons = []
        for drift, seed in product(MODES, seeds):
            comparison = dict(drift=drift, seed=seed)
            for variant in VARIANTS:
                row = by_key[env, drift, variant, seed]
                for metric in ("auc", "nauc", "drop_ratio", "final_return",
                               "recovery_pct", "recovery_steps", "censored_changes"):
                    comparison[f"{variant}_{metric}"] = row[metric]
            comparisons.append(comparison)
        write_csv(f"{env}.csv", comparisons)
        print(OUTPUT / f"{env}.csv")


if __name__ == "__main__":
    main()
