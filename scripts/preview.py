import argparse
import json
from pathlib import Path

import pandas as pd

from scripts.validation.regularization import (
    C_VALUES,
    FAMILIES,
    _format_c_power_of_two,
    build_summary_table,
    compute_metrics,
    load_experiment_runs,
)
from src.utils.paths import RESULTS_DIR
from src.utils.splits import load_cv_splits
from src.utils.statistics import compute_aurc

BASELINE_C = 1.0
PATIENCE = 2
IMPROVE_TOL = 0.01
WORSEN_TOL = 0.02


def find_run_stems(
    exp_dir: Path, short_name: str, seed: int
) -> dict[tuple[str, str, float], list[str]]:
    """Map (model_key, feat_key, C) -> list of saved file stems."""
    settings_dir = exp_dir / "settings"
    if not settings_dir.exists():
        return {}

    stems_by_key: dict[tuple[str, str, float], list[str]] = {}
    for settings_path in sorted(settings_dir.glob("*.json")):
        with open(settings_path, "r", encoding="utf-8") as f:
            cfg = json.load(f)

        if cfg.get("dataset") != short_name or cfg.get("seed") != seed:
            continue
        if "C" not in cfg or "features" not in cfg:
            continue

        model_key = settings_path.stem.rsplit("_", 1)[0]
        key = (model_key, cfg["features"], float(cfg["C"]))
        stems_by_key.setdefault(key, []).append(settings_path.stem)

    return stems_by_key


def simulate_early_stop(
    cv_runs: dict,
) -> tuple[dict, set[tuple[str, str, float]], pd.DataFrame]:
    filtered_runs = {}
    to_delete_keys: set[tuple[str, str, float]] = set()
    stop_logs = []

    for model_key, feat_key, family_label in FAMILIES:
        ref_aurc = None
        best_aurc = None
        stale = 0
        stopped = False
        stopped_at = None
        reason = "full grid"
        kept = 0
        removed = 0

        for c_val in C_VALUES:
            key = (model_key, feat_key, float(c_val))
            if key not in cv_runs:
                continue

            if stopped:
                to_delete_keys.add(key)
                removed += 1
                continue

            cv_data = cv_runs[key]
            filtered_runs[key] = cv_data
            kept += 1

            aurc = compute_aurc(cv_data["y_true"], cv_data["probs"])

            if ref_aurc is None:
                ref_aurc = aurc
                best_aurc = aurc
                continue

            if aurc < best_aurc:
                best_aurc = aurc

            if aurc <= ref_aurc * (1.0 - IMPROVE_TOL):
                ref_aurc = aurc
                stale = 0
            elif c_val >= BASELINE_C:
                stale += 1

            worsened = aurc >= best_aurc * (1.0 + WORSEN_TOL)
            stagnated = stale >= PATIENCE

            if worsened or stagnated:
                stopped = True
                stopped_at = c_val
                if worsened:
                    rel = (
                        (aurc / best_aurc - 1.0) * 100.0
                        if best_aurc > 0
                        else float("inf")
                    )
                    reason = f"worsening (+{rel:.2f}% vs best)"
                else:
                    reason = f"stagnation ({stale} steps >= C={BASELINE_C:g})"

        stop_logs.append({
            "Model / Features": family_label,
            "Kept C": kept,
            "Removed C": removed,
            "Stopped at C": (
                _format_c_power_of_two(stopped_at)
                if stopped_at is not None
                else "full"
            ),
            "Reason": reason,
        })

    return filtered_runs, to_delete_keys, pd.DataFrame(stop_logs)


def collect_files_to_delete(
    exp_dir: Path,
    to_delete_keys: set[tuple[str, str, float]],
    stems_by_key: dict[tuple[str, str, float], list[str]],
) -> list[Path]:
    files: list[Path] = []
    for key in sorted(to_delete_keys):
        for stem in stems_by_key.get(key, []):
            files.extend(sorted(exp_dir.glob(f"*/{stem}.*")))
    return files


def main(
    short_name: str, seed: int, n_splits: int = 5, apply: bool = False
) -> None:
    exp_dir = RESULTS_DIR / f"{short_name}/cv{n_splits}" / "regularization"
    cv_runs = load_experiment_runs(exp_dir, short_name, seed)
    folds = (
        [None]
        if n_splits == 1
        else load_cv_splits(
            short_name=short_name, seed=seed, n_splits=n_splits
        )[1]
    )

    filtered_runs, to_delete_keys, stop_df = simulate_early_stop(cv_runs)
    stems_by_key = find_run_stems(exp_dir, short_name, seed)
    files_to_delete = collect_files_to_delete(
        exp_dir, to_delete_keys, stems_by_key
    )

    full_summary = build_summary_table(compute_metrics(cv_runs, folds))
    sim_summary = build_summary_table(compute_metrics(filtered_runs, folds))

    comparison = sim_summary.merge(
        full_summary[["Model / Features", "C*"]].rename(
            columns={"C*": "C* (full grid)"}
        ),
        on="Model / Features",
        how="left",
    )
    comparison["Same C*?"] = comparison["C*"] == comparison["C* (full grid)"]

    print(f"=== Early Stop Pruning ({short_name.upper()}, cv{n_splits}) ===")
    print(stop_df.to_string(index=False))
    print("\n=== Summary (After Pruning vs Full Grid) ===")
    print(comparison.to_string(index=False))

    print(f"\nFiles matching post-early-stop runs: {len(files_to_delete)}")
    if not apply:
        for path in files_to_delete:
            print(f"  [DRY-RUN] {path.relative_to(exp_dir)}")
        if files_to_delete:
            print("\nRe-run with --apply to permanently delete these files.")
        return

    for path in files_to_delete:
        path.unlink()
        print(f"  [DELETED] {path.relative_to(exp_dir)}")
    print(f"\nDeleted {len(files_to_delete)} files from {exp_dir}.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--short_name", type=str, required=True, choices=["imdb", "rt", "yelp"]
    )
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--n_splits", type=int, default=5)
    parser.add_argument(
        "--apply",
        action="store_true",
        help="Actually delete files instead of running in dry-run mode.",
    )
    args = parser.parse_args()

    main(args.short_name, args.seed, n_splits=args.n_splits, apply=args.apply)