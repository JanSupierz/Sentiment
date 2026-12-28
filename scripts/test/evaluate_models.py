import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
from tqdm.auto import tqdm
import yaml

from src.utils.paths import PROJECT_ROOT, RESULTS_DIR
from src.utils.statistics import (
    compare_paired_predictions,
    format_pvalue,
    holm_bonferroni,
    mcnemar_test,
    paired_accuracy_non_inferiority,
)

SKLEARN_FAMILIES = [
    ("lr", "BoW", "LR / BoW"),
    ("lr", "TF-IDF", "LR / TF-IDF"),
    ("linear_svm", "BoW", "SVM / BoW"),
    ("linear_svm", "TF-IDF", "SVM / TF-IDF"),
]

CUSTOM_FAMILIES = [
    ("lr", "cBoW", "LR / cBoW"),
    ("lr", "cTF-IDF", "LR / cTF-IDF"),
    ("linear_svm", "cBoW", "SVM / cBoW"),
    ("linear_svm", "cTF-IDF", "SVM / cTF-IDF"),
]

FEATURE_TO_BASELINE = {
    "cBoW": "BoW",
    "cTF-IDF": "TF-IDF",
}

MODE_TO_YAML_KEY = {
    "max_acc": "threshold_max",
    "one_se": "threshold_one_se",
}

MODE_LABELS = {
    "one_se": ("1-SE", "1se"),
    "max_acc": ("Max-Acc", "max_acc"),
}

CASED_EXP = "cased_vs_uncased"
CUSTOM_EXP = "custom"
BERT_EXP = "bert"
CASCADE_EXP = "cascade"

EXPANDED_REP = "text_expanded"
FROZEN_TOKEN_TYPE = "tokens_lower"
FROZEN_Z = 1.0


def _default_workers() -> int:
    try:
        import psutil

        phys = psutil.cpu_count(logical=False)
        if phys:
            return max(1, int(phys))
    except ImportError:
        pass
    return max(1, (os.cpu_count() or 2) - 1)


# =============================================================================
# Pairwise statistical comparison (delegates to src.utils.statistics)
# =============================================================================


def compare_pair(
    base_run: dict,
    cand_run: dict,
    n_resamples: int,
    boot_seed: int,
    include_selective: bool = True,
    ni_margin: float | None = None,
) -> dict:
    if not np.array_equal(base_run["y_true"], cand_run["y_true"]):
        raise ValueError("Mismatched true_label ordering between paired runs.")

    y_true = base_run["y_true"]
    p_base = base_run["probs"]
    p_cand = cand_run["probs"]

    if include_selective:
        res = compare_paired_predictions(
            y_true,
            p_base,
            p_cand,
            n_resamples=n_resamples,
            seed=boot_seed,
        )
    else:
        base_acc = float(np.mean((p_base > 0.5).astype(int) == y_true) * 100.0)
        cand_acc = float(np.mean((p_cand > 0.5).astype(int) == y_true) * 100.0)
        p_mc, n01, n10 = mcnemar_test(y_true, p_base, p_cand)
        res = {
            "base_acc": base_acc,
            "cand_acc": cand_acc,
            "delta_acc": cand_acc - base_acc,
            "n01": n01,
            "n10": n10,
            "p_mcnemar": p_mc,
        }

    if ni_margin is not None:
        ni = paired_accuracy_non_inferiority(
            y_true, p_base, p_cand, margin_pp=ni_margin, alpha=0.05
        )
        res.update({
            "ci_low_pp": ni["ci_low_pp"],
            "ci_high_pp": ni["ci_high_pp"],
            "p_non_inferiority": ni["p_non_inferiority"],
        })

    return res


def _eval_task(task: dict) -> tuple[str, int, dict]:
    """Top-level worker function for ProcessPoolExecutor."""
    res = compare_pair(
        task["base_run"],
        task["cand_run"],
        n_resamples=task["n_resamples"],
        boot_seed=task["boot_seed"],
        include_selective=task["include_selective"],
        ni_margin=task["ni_margin"],
    )
    row = {
        "scope": task["scope"],
        "comparison": task["comparison"],
        **task.get("extra", {}),
        **res,
    }
    return task["table"], task["order"], row


def finalize_table(
    raw_rows: list[dict],
    extra_cols: list[str] | None = None,
    include_selective: bool = True,
    ni_margin: float | None = None,
) -> pd.DataFrame:
    if not raw_rows:
        return pd.DataFrame()

    p_mc_adj = holm_bonferroni([r["p_mcnemar"] for r in raw_rows])
    p_ni_adj = (
        holm_bonferroni([r["p_non_inferiority"] for r in raw_rows])
        if ni_margin is not None
        else [None] * len(raw_rows)
    )
    if include_selective:
        p_au_adj = holm_bonferroni([r["p_aurc"] for r in raw_rows])
        p_ea_adj = holm_bonferroni([r["p_eaurc"] for r in raw_rows])
    else:
        p_au_adj = [None] * len(raw_rows)
        p_ea_adj = [None] * len(raw_rows)

    rows = []
    for row, pm_adj, pni_adj, pa_adj, pe_adj in zip(
        raw_rows, p_mc_adj, p_ni_adj, p_au_adj, p_ea_adj
    ):
        entry = {
            "Family / Scope": row["scope"],
            "Comparison (Base vs. Cand)": row["comparison"],
        }
        if extra_cols:
            for col in extra_cols:
                entry[col] = row[col]

        entry.update({
            "Base Acc (%)": f"{row['base_acc']:.2f}",
            "Cand Acc (%)": f"{row['cand_acc']:.2f}",
            "Δ Acc (pp, ↑)": f"{row['delta_acc']:+.2f}",
        })

        if ni_margin is not None:
            entry["95% CI Δ Acc (pp)"] = (
                f"[{row['ci_low_pp']:+.2f}, {row['ci_high_pp']:+.2f}]"
            )

        entry.update({
            "n01 / n10": f"{row['n01']} / {row['n10']}",
            "McNemar p (Holm)": format_pvalue(pm_adj, row["delta_acc"]),
        })

        if ni_margin is not None:
            entry[f"Non-Inf. p (δ={ni_margin:g}pp, Holm)"] = format_pvalue(
                pni_adj, show_direction=False, one_sided=True
            )

        if include_selective:
            entry.update({
                "Base AURC (x1e-2)": f"{row['base_aurc']:.2f}",
                "Cand AURC (x1e-2)": f"{row['cand_aurc']:.2f}",
                "Δ AURC (x1e-2, ↓)": f"{row['delta_aurc']:+.2f}",
                "AURC p (Holm)": format_pvalue(pa_adj, row["delta_aurc"]),
                "Base E-AURC (x1e-2)": f"{row['base_eaurc']:.2f}",
                "Cand E-AURC (x1e-2)": f"{row['cand_eaurc']:.2f}",
                "Δ E-AURC (x1e-2, ↓)": f"{row['delta_eaurc']:+.2f}",
                "E-AURC p (Holm)": format_pvalue(pe_adj, row["delta_eaurc"]),
            })

        entry.update({
            "p_mcnemar_raw": round(row["p_mcnemar"], 6),
            "p_mcnemar_holm": round(pm_adj, 6),
        })

        if ni_margin is not None:
            entry.update({
                "ci_low_pp": round(row["ci_low_pp"], 4),
                "ci_high_pp": round(row["ci_high_pp"], 4),
                "p_ni_raw": round(row["p_non_inferiority"], 6),
                "p_ni_holm": round(pni_adj, 6),
            })

        if include_selective:
            entry.update({
                "p_aurc_raw": round(row["p_aurc"], 6),
                "p_aurc_holm": round(pa_adj, 6),
                "p_eaurc_raw": round(row["p_eaurc"], 6),
                "p_eaurc_holm": round(pe_adj, 6),
            })

        rows.append(entry)

    return pd.DataFrame(rows)


# =============================================================================
# Prediction loaders
# =============================================================================


def _read_run(pred_path: Path) -> dict:
    df = pd.read_csv(pred_path)
    return {
        "y_true": df["true_label"].to_numpy(dtype=np.int32),
        "probs": df["probability"].to_numpy(dtype=float),
    }


def _matches_run(cfg: dict, short_name: str, seed: int) -> bool:
    return (
        cfg.get("dataset") == short_name
        and cfg.get("seed") is not None
        and int(cfg["seed"]) == seed
    )


def load_cascade_config_yaml(short_name: str) -> dict:
    """Load frozen certainty thresholds from configs/{short_name}/cascade.yaml."""
    config_path = PROJECT_ROOT / "configs" / short_name / "cascade.yaml"
    if not config_path.exists():
        raise FileNotFoundError(
            f"Missing cascade config: {config_path}. Run cascade optimization first."
        )
    with open(config_path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def load_cased_runs(exp_dir: Path, short_name: str, seed: int) -> dict:
    runs = {}
    for sp in sorted((exp_dir / "settings").glob("*.json")):
        with open(sp, "r", encoding="utf-8") as f:
            data = json.load(f)
        cfg = data.get("settings", data)
        if not _matches_run(cfg, short_name, seed):
            continue

        rep = cfg.get("text_representation")
        lower = cfg.get("lowercase")
        feat = cfg.get("features")
        if rep is None or lower is None or feat is None:
            continue

        model_name = sp.stem.rsplit("_", 1)[0]
        is_expanded = rep == EXPANDED_REP
        runs[(model_name, feat, is_expanded, bool(lower))] = _read_run(
            exp_dir / "raw_predictions" / f"{sp.stem}.csv"
        )
    return runs


def load_custom_runs(exp_dir: Path, short_name: str, seed: int) -> dict:
    runs = {}
    for sp in sorted((exp_dir / "settings").glob("*.json")):
        with open(sp, "r", encoding="utf-8") as f:
            data = json.load(f)
        cfg = data.get("settings", data)
        if not _matches_run(cfg, short_name, seed):
            continue

        z_raw = cfg.get("Z-pruning", cfg.get("Z-prunning"))
        feat = cfg.get("features", cfg.get("variant"))
        tok = cfg.get("token_type")
        if z_raw is None or feat is None or tok != FROZEN_TOKEN_TYPE:
            continue

        model_name = sp.stem.rsplit("_", 1)[0]
        runs[(model_name, feat, tok, float(z_raw))] = _read_run(
            exp_dir / "raw_predictions" / f"{sp.stem}.csv"
        )
    return runs


def load_bert_run(exp_dir: Path, short_name: str, seed: int) -> dict:
    matched = []
    for sp in sorted((exp_dir / "settings").glob("*.json")):
        with open(sp, "r", encoding="utf-8") as f:
            data = json.load(f)
        cfg = data.get("settings", data)
        if not _matches_run(cfg, short_name, seed):
            continue
        matched.append(_read_run(exp_dir / "raw_predictions" / f"{sp.stem}.csv"))

    if not matched:
        raise FileNotFoundError(
            f"No BERT predictions found in {exp_dir} for {short_name}, seed={seed}"
        )
    return matched[-1]


def load_cascade_runs(
    exp_dir: Path,
    short_name: str,
    seed: int,
    cascade_cfg: dict,
    mode: str = "one_se",
) -> dict:
    """Load saved TEST cascade evaluations matching configs/{short_name}/cascade.yaml."""
    settings_dir = exp_dir / "settings"
    if not settings_dir.exists():
        raise FileNotFoundError(
            f"No cascade predictions found in {exp_dir}. "
            "Run test prediction with --groups cascade first."
        )

    yaml_key = MODE_TO_YAML_KEY[mode]
    runs = {}
    for sp in sorted(settings_dir.glob("*.json")):
        with open(sp, "r", encoding="utf-8") as f:
            data = json.load(f)
        cfg = data.get("settings", data)
        if not _matches_run(cfg, short_name, seed):
            continue

        base_model = cfg.get("base_model")
        feat = cfg.get("features")
        tok = cfg.get("token_type")
        z_raw = cfg.get("Z-pruning", cfg.get("Z-prunning"))
        if (
            base_model is None
            or feat is None
            or tok != FROZEN_TOKEN_TYPE
            or z_raw is None
            or float(z_raw) != FROZEN_Z
            or cfg.get("mode") != mode
        ):
            continue

        expected_thr = (
            (cascade_cfg.get(base_model) or {}).get(feat, {}).get(yaml_key)
        )
        c_thr = cfg.get("certainty_threshold")
        if expected_thr is None or c_thr is None:
            continue
        if not np.isclose(float(c_thr), float(expected_thr), atol=1e-6):
            continue

        run = _read_run(exp_dir / "raw_predictions" / f"{sp.stem}.csv")
        run["certainty_threshold"] = float(c_thr)
        run["delegated_ratio"] = float(cfg["delegated_ratio"])
        runs[(base_model, feat)] = run

    return runs


# =============================================================================
# Task builder for parallel execution
# =============================================================================


def build_all_tasks(
    cased_test: dict,
    custom_test: dict,
    bert_test: dict,
    cascade_test: dict,
    cascade_mode: str,
    ni_margin: float,
    n_resamples: int,
    boot_seed: int,
) -> list[dict]:
    tasks: list[dict] = []

    def _add(
        table: str,
        order: int,
        scope: str,
        comparison: str,
        base_run: dict,
        cand_run: dict,
        include_selective: bool = True,
        margin: float | None = None,
        extra: dict | None = None,
    ) -> None:
        tasks.append({
            "table": table,
            "order": order,
            "scope": scope,
            "comparison": comparison,
            "base_run": base_run,
            "cand_run": cand_run,
            "n_resamples": n_resamples,
            "boot_seed": boot_seed,
            "include_selective": include_selective,
            "ni_margin": margin,
            "extra": extra or {},
        })

    # H1 (12 tasks)
    variants = [
        ((False, True), "Uncased"),
        ((True, False), "Expanded"),
        ((True, True), "Uncased + Expanded"),
    ]
    idx = 0
    for model_key, feat_key, fam_label in SKLEARN_FAMILIES:
        base_run = cased_test[(model_key, feat_key, False, False)]
        for (is_exp, is_low), var_label in variants:
            cand_run = cased_test[(model_key, feat_key, is_exp, is_low)]
            _add("h1", idx, fam_label, f"Cased vs. {var_label}", base_run, cand_run)
            idx += 1

    # H2 (4 tasks)
    for i, (model_key, feat_key, fam_label) in enumerate(CUSTOM_FAMILIES):
        base_run = cased_test[(model_key, FEATURE_TO_BASELINE[feat_key], True, True)]
        cand_run = custom_test[(model_key, feat_key, FROZEN_TOKEN_TYPE, 0.0)]
        _add(
            "h2",
            i,
            fam_label,
            "sklearn (Uncased+Exp) vs. Custom (Z=0)",
            base_run,
            cand_run,
        )

    # H3 (4 tasks)
    for i, (model_key, feat_key, fam_label) in enumerate(CUSTOM_FAMILIES):
        base_run = custom_test[(model_key, feat_key, FROZEN_TOKEN_TYPE, 0.0)]
        cand_run = custom_test[(model_key, feat_key, FROZEN_TOKEN_TYPE, FROZEN_Z)]
        _add("h3", i, fam_label, f"Z=0 vs. Z={FROZEN_Z:g}", base_run, cand_run)

    # H4 (4 tasks)
    mode_label, _ = MODE_LABELS[cascade_mode]
    for i, (model_key, feat_key, fam_label) in enumerate(CUSTOM_FAMILIES):
        key = (model_key, feat_key)
        if key not in cascade_test:
            raise KeyError(
                f"Missing cascade test run for {key} (mode={cascade_mode}). "
                "Ensure test prediction was run after updating cascade.yaml."
            )
        casc_run = cascade_test[key]
        _add(
            "h4",
            i,
            fam_label,
            f"DistilBERT vs. Cascade ({mode_label}, Z={FROZEN_Z:g})",
            bert_test,
            casc_run,
            include_selective=False,
            margin=ni_margin,
            extra={
                "CV Cutoff (%)": f"{casc_run['certainty_threshold'] * 100:.2f}",
                "Test Delegated (%)": f"{casc_run['delegated_ratio'] * 100:.2f}",
            },
        )

    # H5a (2 tasks)
    for i, (model_key, model_label) in enumerate([("lr", "LR"), ("linear_svm", "SVM")]):
        bow_run = custom_test[(model_key, "cBoW", FROZEN_TOKEN_TYPE, FROZEN_Z)]
        tfidf_run = custom_test[(model_key, "cTF-IDF", FROZEN_TOKEN_TYPE, FROZEN_Z)]
        _add("h5a", i, f"{model_label} (Z={FROZEN_Z:g})", "cBoW vs. cTF-IDF", bow_run, tfidf_run)

    # H5b (2 tasks)
    for i, feat_key in enumerate(["cBoW", "cTF-IDF"]):
        lr_run = custom_test[("lr", feat_key, FROZEN_TOKEN_TYPE, FROZEN_Z)]
        svm_run = custom_test[("linear_svm", feat_key, FROZEN_TOKEN_TYPE, FROZEN_Z)]
        _add("h5b", i, f"{feat_key} (Z={FROZEN_Z:g})", "LR vs. SVM", lr_run, svm_run)

    return tasks


def _display_df(df: pd.DataFrame) -> pd.DataFrame:
    raw_cols = [
        "p_mcnemar_raw",
        "p_mcnemar_holm",
        "ci_low_pp",
        "ci_high_pp",
        "p_ni_raw",
        "p_ni_holm",
        "p_aurc_raw",
        "p_aurc_holm",
        "p_eaurc_raw",
        "p_eaurc_holm",
    ]
    return df.drop(columns=[c for c in raw_cols if c in df.columns])


def main(
    short_name: str,
    seed: int,
    cascade_mode: str = "one_se",
    ni_margin: float = 1.0,
    n_resamples: int = 20000,
    boot_seed: int = 42,
    n_workers: int | None = None,
) -> None:
    test_root = RESULTS_DIR / short_name / "test"
    cascade_cfg = load_cascade_config_yaml(short_name)

    cased_test = load_cased_runs(test_root / CASED_EXP, short_name, seed)
    custom_test = load_custom_runs(test_root / CUSTOM_EXP, short_name, seed)
    bert_test = load_bert_run(test_root / BERT_EXP, short_name, seed)
    cascade_test = load_cascade_runs(
        test_root / CASCADE_EXP,
        short_name,
        seed,
        cascade_cfg=cascade_cfg,
        mode=cascade_mode,
    )

    tasks = build_all_tasks(
        cased_test,
        custom_test,
        bert_test,
        cascade_test,
        cascade_mode,
        ni_margin,
        n_resamples,
        boot_seed,
    )

    workers = _default_workers() if n_workers is None else max(1, n_workers)
    grouped: dict[str, list[tuple[int, dict]]] = {
        k: [] for k in ("h1", "h2", "h3", "h4", "h5a", "h5b")
    }

    with tqdm(
        total=len(tasks),
        desc=f"Hypothesis tables ({short_name}, {workers} workers)",
        ncols=95,
    ) as pbar:
        if workers > 1:
            with ProcessPoolExecutor(max_workers=workers) as pool:
                futures = [pool.submit(_eval_task, t) for t in tasks]
                for fut in as_completed(futures):
                    tbl, order, row = fut.result()
                    grouped[tbl].append((order, row))
                    pbar.update(1)
        else:
            for t in tasks:
                tbl, order, row = _eval_task(t)
                grouped[tbl].append((order, row))
                pbar.update(1)

    def _ordered(key: str) -> list[dict]:
        return [row for _, row in sorted(grouped[key], key=lambda x: x[0])]

    h1_df = finalize_table(_ordered("h1"))
    h2_df = finalize_table(_ordered("h2"))
    h3_df = finalize_table(_ordered("h3"))
    h4_df = finalize_table(
        _ordered("h4"),
        extra_cols=["CV Cutoff (%)", "Test Delegated (%)"],
        include_selective=False,
        ni_margin=ni_margin,
    )
    h5a_df = finalize_table(_ordered("h5a"))
    h5b_df = finalize_table(_ordered("h5b"))

    out_dir = RESULTS_DIR / "tables" / "hypotheses" / short_name
    out_dir.mkdir(parents=True, exist_ok=True)
    suffix = f"{short_name}_seed{seed}"
    mode_label, mode_slug = MODE_LABELS[cascade_mode]

    tables = [
        ("H1_cased_vs_uncased_expanded", "H1: Cased vs. Uncased / Expanded / Uncased+Expanded", h1_df),
        ("H2_sklearn_vs_custom_z0", "H2: sklearn (Uncased+Expanded) vs. Custom Tokenizer (Z=0)", h2_df),
        ("H3_z0_vs_z1", f"H3: Custom Z=0 vs. Z={FROZEN_Z:g}", h3_df),
        (
            f"H4_bert_vs_cascade_{mode_slug}",
            f"H4: DistilBERT vs. Cascade ({mode_label} from CV, Z={FROZEN_Z:g}, δ={ni_margin:g} pp)",
            h4_df,
        ),
        ("H5a_cbow_vs_ctfidf", f"H5a: Features (cBoW vs. cTF-IDF, Z={FROZEN_Z:g})", h5a_df),
        ("H5b_lr_vs_svm", f"H5b: Models (LR vs. SVM, Z={FROZEN_Z:g})", h5b_df),
    ]

    md_lines = [
        f"# Hypothesis Test Tables on TEST ({short_name.upper()}, seed={seed})\n",
        (
            f"- Accuracy: exact two-sided McNemar test (Holm-Bonferroni adjusted per table; "
            f"`*` p < 0.05, `**` p < 0.01, `***` p < 0.001).\n"
            f"- Non-inferiority (H4): one-sided paired Wald test (δ={ni_margin:g} pp, "
            f"Holm-Bonferroni adjusted; `*` p < 0.025, `**` p < 0.005, `***` p < 0.0005, "
            f"matching two-sided 95%/99%/99.9% CIs) with two-sided 95% Wald CI for Δ Acc.\n"
            f"- AURC & E-AURC (H1–H3, H5): two-sided paired bootstrap ({n_resamples} resamples, "
            f"seed={boot_seed}; Holm-Bonferroni adjusted per table; "
            f"`*` p < 0.05, `**` p < 0.01, `***` p < 0.001).\n"
        ),
    ]

    for fname, title, df in tables:
        df.to_csv(out_dir / f"{fname}_{suffix}.csv", index=False)
        disp = _display_df(df)
        print(f"\n{'=' * 100}\n{title}\n{'=' * 100}")
        print(disp.to_string(index=False))

        md_lines.append(f"\n## {title}\n")
        md_lines.append(disp.to_markdown(index=False))

    with open(out_dir / f"hypotheses_summary_{suffix}_{mode_slug}.md", "w", encoding="utf-8") as f:
        f.write("\n".join(md_lines) + "\n")

    print(f"\nSaved tables to: {out_dir}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--short_name", type=str, required=True, choices=["imdb", "rt", "yelp"]
    )
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument(
        "--cascade_mode",
        type=str,
        default="one_se",
        choices=["one_se", "max_acc"],
    )
    parser.add_argument(
        "--ni_margin",
        type=float,
        default=1.0,
        help="Non-inferiority margin in percentage points for H4 (default: 1.0 pp).",
    )
    parser.add_argument("--n_resamples", type=int, default=20000)
    parser.add_argument("--boot_seed", type=int, default=42)
    parser.add_argument(
        "--n_workers",
        type=int,
        default=None,
        help="CPU workers for parallel hypothesis testing (default: physical cores).",
    )
    args = parser.parse_args()

    main(
        short_name=args.short_name,
        seed=args.seed,
        cascade_mode=args.cascade_mode,
        ni_margin=args.ni_margin,
        n_resamples=args.n_resamples,
        boot_seed=args.boot_seed,
        n_workers=args.n_workers,
    )