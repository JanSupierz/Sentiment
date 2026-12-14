import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import binomtest


MODEL_LABELS = {
    "linear_svm": "Linear SVM",
    "lr": "LR",
}

TEXT_REP_LABELS = {
    "text_clean": "Clean",
    "text_expanded": "Expanded",
    "tokens_cased": "Cased",
    "tokens_lower": "Uncased",
    "tokens_filtered": "Filtered",
    "tokens_lemmatized": "Lemmatized",
    "tokens_stemmed": "Stemmed",
}


def _format_text_preprocessing(cfg: dict) -> str:
    parts = []
    if "lowercase" in cfg:
        parts.append("Uncased" if cfg["lowercase"] else "Cased")

    raw_rep = cfg.get("text_representation") or cfg.get("token_type")
    if raw_rep is not None:
        parts.append(TEXT_REP_LABELS.get(raw_rep, str(raw_rep)))

    return ", ".join(parts) if parts else "Default"


def _format_features(cfg: dict) -> str:
    feat = cfg.get("features") or cfg.get("variant") or "Unknown"
    z_val = cfg.get("Z-prunning", cfg.get("z_score"))
    if z_val is not None:
        return f"{feat} (Z={z_val})"
    return str(feat)


def _matches_filters(
    run: dict,
    allowed_models: set[str] | None,
    allowed_features: set[str] | None,
    allowed_text: set[str] | None,
    allowed_z: set[float] | None,
) -> bool:
    if allowed_models is not None and run["model_key"] not in allowed_models:
        return False

    if allowed_features is not None and run["raw_feature"] not in allowed_features:
        return False

    if allowed_text is not None and run["raw_text_rep"] not in allowed_text:
        return False

    if allowed_z is not None:
        if run["z_val"] is None or float(run["z_val"]) not in allowed_z:
            return False

    return True


def _mcnemar_pvalue(y_true: np.ndarray, probs_a: np.ndarray, probs_b: np.ndarray) -> float:
    """Exact two-sided McNemar test on paired binary predictions."""
    preds_a = (probs_a > 0.5).astype(int)
    preds_b = (probs_b > 0.5).astype(int)

    correct_a = preds_a == y_true
    correct_b = preds_b == y_true

    b = int(np.sum(correct_a & ~correct_b))
    c = int(np.sum(~correct_a & correct_b))
    n = b + c

    if n == 0:
        return 1.0
    return float(binomtest(min(b, c), n=n, p=0.5, alternative="two-sided").pvalue)


def _holm_bonferroni(p_values: list[float]) -> list[float]:
    """Adjust p-values for multiple many-to-one comparisons."""
    m = len(p_values)
    if m == 0:
        return []

    order = np.argsort(p_values)
    adjusted = np.empty(m, dtype=float)
    running_max = 0.0

    for rank, idx in enumerate(order):
        val = (m - rank) * p_values[idx]
        running_max = max(running_max, val)
        adjusted[idx] = min(1.0, running_max)

    return adjusted.tolist()


def _select_baseline(candidate_runs: list[dict], baseline_id: str | None) -> dict:
    """Pick the highest-accuracy run when baseline_id is None, or match a specific run_id."""
    if not candidate_runs:
        raise ValueError("No candidate runs available to select a baseline.")

    if baseline_id is None:
        return candidate_runs[0]

    matches = [
        r for r in candidate_runs
        if r["run_id"] == baseline_id or r["run_id"].endswith(f"_{baseline_id}")
    ]
    if not matches:
        available = ", ".join(r["run_id"] for r in candidate_runs)
        raise ValueError(
            f"baseline_id '{baseline_id}' not found. Available run_ids: {available}"
        )
    if len(matches) > 1:
        matched = ", ".join(f"{r['exp_name']}/{r['run_id']}" for r in matches)
        raise ValueError(
            f"baseline_id '{baseline_id}' is ambiguous ({matched}). Pass --baseline_exp or the full run_id."
        )
    return matches[0]


def _parse_run(settings_path: Path, exp_name: str) -> dict:
    base_dir = settings_path.parent.parent
    stem = settings_path.stem

    with open(settings_path, "r", encoding="utf-8") as f:
        cfg = json.load(f)

    model_key = cfg.get("model") or stem.rsplit("_", 1)[0]
    raw_feature = str(cfg.get("features") or cfg.get("variant") or "Unknown")
    raw_text_rep = str(cfg.get("text_representation") or cfg.get("token_type") or "")
    z_val = cfg.get("Z-prunning", cfg.get("z_score"))

    report_df = pd.read_csv(base_dir / "classification_reports" / f"{stem}.csv", index_col=0)
    accuracy = float(report_df.loc["accuracy", "f1-score"])

    raw_df = pd.read_csv(base_dir / "raw_predictions" / f"{stem}.csv")

    return {
        "exp_name": exp_name,
        "run_id": stem,
        "dataset": cfg.get("dataset", "unknown"),
        "seed": cfg.get("seed", 0),
        "model_key": model_key,
        "raw_feature": raw_feature,
        "raw_text_rep": raw_text_rep,
        "z_val": z_val,
        "text": _format_text_preprocessing(cfg),
        "features": _format_features(cfg),
        "model": MODEL_LABELS.get(model_key, model_key),
        "accuracy": accuracy,
        "y_true": raw_df["true_label"].to_numpy(),
        "probs": raw_df["probability"].to_numpy(),
    }


def _load_runs(base_dir: Path, exp_name: str) -> list[dict]:
    settings_dir = base_dir / "settings"
    return [_parse_run(p, exp_name) for p in sorted(settings_dir.glob("*.json"))]


def generate_tables(
    split: str = "val",
    test_name: str = "cased_vs_uncased",
    dataset: str | None = None,
    seed: int | None = None,
    baseline_exp: str | None = None,
    baseline_id: str | None = None,
    models: list[str] | None = None,
    features: list[str] | None = None,
    text: list[str] | None = None,
    z_values: list[float] | None = None,
    tag: str | None = None,
    alpha: float = 0.05,
    holm_correction: bool = True,
) -> list[Path]:
    base_dir = Path("results") / split / test_name
    runs = _load_runs(base_dir, exp_name=test_name)

    if not runs:
        raise FileNotFoundError(f"No settings JSON files found in {base_dir / 'settings'}")

    prev_runs = None
    if baseline_exp is not None and baseline_exp != test_name:
        prev_dir = Path("results") / split / baseline_exp
        prev_runs = _load_runs(prev_dir, exp_name=baseline_exp)
        if not prev_runs:
            raise FileNotFoundError(f"No settings JSON files found in {prev_dir / 'settings'}")

    allowed_models = set(models) if models is not None else None
    allowed_features = set(features) if features is not None else None
    allowed_text = set(text) if text is not None else None
    allowed_z = {float(z) for z in z_values} if z_values is not None else None

    groups = sorted({(r["dataset"], r["seed"]) for r in runs})
    if dataset is not None:
        groups = [g for g in groups if g[0] == dataset]
    if seed is not None:
        groups = [g for g in groups if g[1] == seed]

    save_dir = Path("tables") / split
    save_dir.mkdir(parents=True, exist_ok=True)
    saved_paths = []

    for ds_name, run_seed in groups:
        all_group_runs = [
            r for r in runs if r["dataset"] == ds_name and r["seed"] == run_seed
        ]
        all_group_runs.sort(key=lambda r: r["accuracy"], reverse=True)

        filtered_runs = [
            r for r in all_group_runs
            if _matches_filters(r, allowed_models, allowed_features, allowed_text, allowed_z)
        ]
        if not filtered_runs:
            raise ValueError(
                f"No runs left for {ds_name} seed={run_seed} after applying filters "
                f"(models={models}, features={features}, text={text}, z={z_values})."
            )

        if prev_runs is not None:
            prev_all = [
                r for r in prev_runs if r["dataset"] == ds_name and r["seed"] == run_seed
            ]
            prev_all.sort(key=lambda r: r["accuracy"], reverse=True)
            if baseline_id is not None:
                baseline = _select_baseline(prev_all, baseline_id)
            else:
                prev_has_z = any(r["z_val"] is not None for r in prev_all)
                prev_filtered = [
                    r for r in prev_all
                    if _matches_filters(
                        r,
                        allowed_models,
                        allowed_features,
                        allowed_text,
                        allowed_z if prev_has_z else None,
                    )
                ]
                baseline = _select_baseline(prev_filtered or prev_all, None)
        elif baseline_id is not None:
            in_current = [
                r for r in all_group_runs
                if r["run_id"] == baseline_id or r["run_id"].endswith(f"_{baseline_id}")
            ]
            if in_current:
                baseline = _select_baseline(in_current, baseline_id)
            else:
                cross_matches = [
                    _parse_run(p, p.parent.parent.name)
                    for p in sorted((Path("results") / split).glob("*/settings/*.json"))
                    if p.stem == baseline_id or p.stem.endswith(f"_{baseline_id}")
                ]
                cross_matches = [
                    r for r in cross_matches
                    if r["dataset"] == ds_name and r["seed"] == run_seed
                ]
                baseline = _select_baseline(cross_matches, baseline_id)
        else:
            baseline = _select_baseline(filtered_runs, None)

        others = [
            r for r in filtered_runs
            if not (r["exp_name"] == baseline["exp_name"] and r["run_id"] == baseline["run_id"])
        ]
        table_runs = sorted([baseline] + others, key=lambda r: r["accuracy"], reverse=True)

        raw_pvals = []
        for r in others:
            if not np.array_equal(baseline["y_true"], r["y_true"]):
                raise ValueError(
                    f"Mismatched true_label ordering for {ds_name} seed={run_seed}: "
                    f"{r['text']} / {r['features']} / {r['model']}"
                )
            raw_pvals.append(_mcnemar_pvalue(baseline["y_true"], baseline["probs"], r["probs"]))

        pvals = _holm_bonferroni(raw_pvals) if holm_correction else raw_pvals
        pval_by_key = {(r["exp_name"], r["run_id"]): p for r, p in zip(others, pvals)}

        rows = []
        for rank, r in enumerate(table_runs, start=1):
            is_base = (r["exp_name"] == baseline["exp_name"]) and (r["run_id"] == baseline["run_id"])
            p_val = np.nan if is_base else pval_by_key[(r["exp_name"], r["run_id"])]
            rows.append({
                "rank": rank,
                "exp_name": r["exp_name"],
                "run_id": r["run_id"],
                "is_baseline": is_base,
                "text": r["text"],
                "features": r["features"],
                "model": r["model"],
                "accuracy": r["accuracy"],
                "sig_worse": False if is_base else bool((p_val < alpha) and (r["accuracy"] < baseline["accuracy"])),
                "p_value": p_val,
            })

        if tag:
            suffix = f"_{tag}"
        else:
            filter_parts = []
            if allowed_models:
                filter_parts.extend(sorted(allowed_models))
            if allowed_features:
                filter_parts.extend(sorted(allowed_features))
            if allowed_text:
                filter_parts.extend(sorted(allowed_text))
            if allowed_z:
                filter_parts.extend(f"z{z:g}" for z in sorted(allowed_z))
            suffix = f"_{'_'.join(filter_parts)}" if filter_parts else ""

        out_path = save_dir / f"{test_name}_{ds_name}_seed{run_seed}{suffix}.csv"
        pd.DataFrame(rows).to_csv(out_path, index=False)

        json_path = out_path.with_suffix(".json")
        json_path.write_text(
            json.dumps(
                {
                    "best_id": table_runs[0]["run_id"],
                    "baseline_id": baseline["run_id"],
                },
                indent=2,
            ) + "\n",
            encoding="utf-8",
        )

        saved_paths.append(out_path)
        if holm_correction:
            print(
                f"Holm-Bonferroni correction ({ds_name}, seed={run_seed}): "
                f"{len(others)} models compared against baseline '{baseline['run_id']}' "
                f"({len(table_runs)} total models in table)"
            )
        else:
            print(
                f"Holm-Bonferroni correction ({ds_name}, seed={run_seed}): "
                f"disabled ({len(others)} uncorrected comparisons across {len(table_runs)} total models)"
            )
        print(
            f"Saved -> {out_path} & {json_path.name} "
            f"(best={table_runs[0]['run_id']}, acc={table_runs[0]['accuracy']:.4f})"
        )

    return saved_paths


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", type=str, default="val")
    parser.add_argument("--test_name", type=str, default="cased_vs_uncased")
    parser.add_argument("--short_name", type=str, default=None)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--baseline_exp", type=str, default=None)
    parser.add_argument("--baseline_id", type=str, default=None)
    parser.add_argument("--models", nargs="+", default=None)
    parser.add_argument("--features", nargs="+", default=None)
    parser.add_argument("--text", nargs="+", default=None)
    parser.add_argument("--z", nargs="+", type=float, default=None)
    parser.add_argument("--tag", type=str, default=None)
    parser.add_argument("--alpha", type=float, default=0.05)
    parser.add_argument("--no_holm", action="store_true")
    args = parser.parse_args()

    generate_tables(
        split=args.split,
        test_name=args.test_name,
        dataset=args.short_name,
        seed=args.seed,
        baseline_exp=args.baseline_exp,
        baseline_id=args.baseline_id,
        models=args.models,
        features=args.features,
        text=args.text,
        z_values=args.z,
        tag=args.tag,
        alpha=args.alpha,
        holm_correction=not args.no_holm,
    )