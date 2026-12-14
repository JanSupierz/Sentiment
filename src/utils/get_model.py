from pathlib import Path

from src.utils.load_runs import load_runs


def get_best(
    experiment_name: str,
    short_name: str,
    seed: int,
    model_name: str | None = None,
    features: str | None = None,
    z: float | None = None,
    split: str = "val",
) -> str:
    """Return the run_id (filename stem) of the highest-accuracy matching run."""
    results_dir = Path("results") / split / experiment_name
    runs = load_runs(results_dir)
    runs = [r for r in runs if r["dataset"] == short_name and r["seed"] == seed]

    if model_name is not None:
        runs = [r for r in runs if r["model"] == model_name]

    if features is not None:
        runs = [r for r in runs if (r.get("features") or r.get("variant")) == features]

    if z is not None:
        runs = [
            r for r in runs
            if r.get("Z-prunning") is not None and float(r["Z-prunning"]) == float(z)
        ]

    if not runs:
        raise ValueError("No matching runs found.")

    return max(runs, key=lambda r: r["accuracy"])["run_id"]


def get_model(
    experiment_name: str,
    short_name: str,
    seed: int,
    params: dict,
    split: str = "val",
) -> str:
    """Return the run_id matching the exact settings specified in params."""
    results_dir = Path("results") / split / experiment_name
    runs = load_runs(results_dir)
    runs = [r for r in runs if r["dataset"] == short_name and r["seed"] == seed]

    matched = [
        r for r in runs
        if all(k in r and r[k] == v for k, v in params.items())
    ]

    if not matched:
        raise ValueError(f"No matching run found for params={params}.")
    if len(matched) > 1:
        ids = [r["run_id"] for r in matched]
        raise ValueError(f"Expected 1 matching run, found {len(matched)}: {ids}")

    return matched[0]["run_id"]