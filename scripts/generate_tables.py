import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from src.utils.load_runs import load_runs
from src.utils.mcnemar import holm_bonferroni, mcnemar_pvalue

COL_ORDER = [
    ("linear_svm", "TF-IDF", "SVM (TF-IDF)"),
    ("linear_svm", "BoW", "SVM (BoW)"),
    ("lr", "TF-IDF", "LR (TF-IDF)"),
    ("lr", "BoW", "LR (BoW)"),
]

ROW_ORDER = [
    "Cased, Clean",
    "Cased, Expanded",
    "Uncased, Clean",
    "Uncased, Expanded",
]

FACTOR_CONTRASTS = [
    # (czynnik, stan_bazowy, stan_docelowy, kontekst)
    ("Casing", "Cased, Clean", "Uncased, Clean", "Clean"),
    ("Casing", "Cased, Expanded", "Uncased, Expanded", "Expanded"),
    ("Expansion", "Cased, Clean", "Cased, Expanded", "Cased"),
    ("Expansion", "Uncased, Clean", "Uncased, Expanded", "Uncased"),
]

FACTOR_META = {
    "Casing": {
        "slug": "casing",
        "from_col": "Cased",
        "to_col": "Uncased",
        "desc": r"lowercasing (Cased $\rightarrow$ Uncased)",
    },
    "Expansion": {
        "slug": "expansion",
        "from_col": "Clean",
        "to_col": "Expanded",
        "desc": r"contraction expansion (Clean $\rightarrow$ Expanded)",
    },
}


def _row_label(r: dict) -> str:
    casing = "Uncased" if r["lowercase"] else "Cased"
    rep = "Expanded" if r["text_representation"] == "text_expanded" else "Clean"
    return f"{casing}, {rep}"


def _check_aligned(run_a: dict, run_b: dict) -> None:
    if not np.array_equal(run_a["y_true"], run_b["y_true"]):
        raise ValueError(
            f"Mismatched y_true between {run_a['run_id']} and {run_b['run_id']}"
        )


def _factor_table_latex(
    df: pd.DataFrame,
    factor: str,
    ds_name: str,
    run_seed: int,
    alpha: float,
) -> str:
    meta = FACTOR_META[factor]
    lines = [
        r"\begin{table}[t]",
        r"\centering",
        f"\\caption{{Effect of {meta['desc']} on {ds_name.upper()} (seed {run_seed}). "
        f"Exact McNemar test with Holm--Bonferroni correction across $m={len(df)}$ "
        f"comparisons ($\\alpha = {alpha}$).}}",
        f"\\label{{tab:{meta['slug']}_effects_{ds_name}_s{run_seed}}}",
        r"\begin{tabular}{@{}llccccc@{}}",
        r"\toprule",
        f"Model / Features & Context & {meta['from_col']} (\\%) & {meta['to_col']} (\\%) & "
        r"$\Delta$ (p.p.) & $p_{\text{raw}}$ & $p_{\text{Holm}}$ \\",
        r"\midrule",
    ]

    for _, row in df.iterrows():
        sig_tex = (
            r" $\uparrow$" if row["sig"] == "↑"
            else r" $\downarrow$" if row["sig"] == "↓"
            else ""
        )
        lines.append(
            f"{row['model_features']} & {row['context']} & "
            f"{row['acc_from']:.2f} & {row['acc_to']:.2f} & "
            f"{row['delta_pp']:+.2f}{sig_tex} & "
            f"{row['p_raw']:.4f} & {row['p_holm']:.4f} \\\\"
        )

    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    return "\n".join(lines) + "\n"


def analyze_cased_vs_uncased(
    split: str = "cv5",
    test_name: str = "cased_vs_uncased",
    dataset: str | None = None,
    seed: int | None = None,
    baseline: str | None = None,
    baseline_exp: str | None = None,
    alpha: float = 0.05,
) -> None:
    base_dir = Path("results") / split / test_name
    runs = load_runs(base_dir)
    if not runs:
        raise FileNotFoundError(f"No runs found in {base_dir}")

    available = sorted({(r["dataset"], r["seed"]) for r in runs})
    if dataset is not None:
        runs = [r for r in runs if r["dataset"] == dataset]
    if seed is not None:
        runs = [r for r in runs if r["seed"] == seed]
    if not runs:
        raise ValueError(
            f"No runs found in {base_dir} for dataset={dataset}, seed={seed}. "
            f"Available: {available}"
        )

    ds_name = dataset or runs[0]["dataset"]
    run_seed = seed if seed is not None else runs[0]["seed"]

    # Indeksowanie: (model, features, row_label) -> run
    by_key = {(r["model"], r["features"], _row_label(r)): r for r in runs}
    global_best = max(runs, key=lambda r: r["accuracy"])

    # --- 1. Test względem baseline'u (lub najlepszego modelu, jeśli brak --baseline) ---
    if baseline is not None:
        ref_exp = baseline_exp or test_name
        ref_pool = runs if ref_exp == test_name else load_runs(Path("results") / split / ref_exp)
        matched_ref = [r for r in ref_pool if r["run_id"] == baseline]
        if not matched_ref:
            raise ValueError(
                f"Baseline run_id='{baseline}' not found in results/{split}/{ref_exp}"
            )
        ref_run = matched_ref[0]
        ref_in_runs = ref_exp == test_name
    else:
        ref_run = global_best
        ref_in_runs = True

    others = [r for r in runs if not (ref_in_runs and r["run_id"] == ref_run["run_id"])]

    raw_global_p = []
    for r in others:
        _check_aligned(ref_run, r)
        raw_global_p.append(
            mcnemar_pvalue(ref_run["y_true"], ref_run["probs"], r["probs"])
        )

    adj_global_p = holm_bonferroni(raw_global_p)
    global_p_map = {r["run_id"]: p for r, p in zip(others, adj_global_p)}
    if ref_in_runs:
        global_p_map[ref_run["run_id"]] = np.nan

    # Budowa macierzy 4x4 (CSV + LaTeX)
    col_best_id = {}
    for model_key, feat, _ in COL_ORDER:
        col_runs = [by_key[(model_key, feat, row)] for row in ROW_ORDER]
        col_best_id[(model_key, feat)] = max(col_runs, key=lambda r: r["accuracy"])["run_id"]

    ref_desc = (
        "the pre-specified reference baseline"
        if baseline is not None
        else "the overall best"
    )
    sig_desc = (
        r"$\dagger$ / $*$ indicate a statistically significant drop / gain vs.\ "
        if baseline is not None
        else r"$\dagger$ indicates a statistically significant drop vs.\ "
    )

    matrix_rows = []
    latex_lines = [
        r"\begin{table}[t]",
        r"\centering",
        f"\\caption{{Validation accuracy (\\%) on {ds_name.upper()} (seed {run_seed}). "
        r"Best overall in \textbf{bold}, best per column \underline{underlined}. "
        f"{sig_desc}{ref_desc} "
        f"(exact McNemar test, Holm--Bonferroni corrected across $m={len(others)}$, $p < {alpha}$).}}",
        f"\\label{{tab:casing_expansion_{ds_name}_s{run_seed}}}",
        r"\begin{tabular}{@{}lcccc@{}}",
        r"\toprule",
        r"\multirow{2}{*}{Text Preprocessing} & \multicolumn{2}{c}{Linear SVM} & \multicolumn{2}{c}{Logistic Regression} \\",
        r"\cmidrule(lr){2-3} \cmidrule(lr){4-5}",
        r" & TF-IDF & BoW & TF-IDF & BoW \\",
        r"\midrule",
    ]

    for row_label in ROW_ORDER:
        csv_row = {"Preprocessing": row_label}
        tex_cells = [row_label]
        for model_key, feat, col_label in COL_ORDER:
            r = by_key[(model_key, feat, row_label)]
            acc_pct = r["accuracy"] * 100.0
            p_adj = global_p_map[r["run_id"]]
            is_global_best = r["run_id"] == global_best["run_id"]
            is_col_best = r["run_id"] == col_best_id[(model_key, feat)]
            is_ref = ref_in_runs and (r["run_id"] == ref_run["run_id"])
            sig_worse = (not is_ref) and (p_adj < alpha) and (r["accuracy"] < ref_run["accuracy"])
            sig_better = (not is_ref) and (p_adj < alpha) and (r["accuracy"] > ref_run["accuracy"])

            csv_row[col_label] = round(acc_pct, 2)
            csv_row[f"{col_label} p_holm"] = p_adj

            val_str = f"{acc_pct:.2f}"
            if is_global_best:
                val_str = rf"\textbf{{{val_str}}}"
            elif is_col_best:
                val_str = rf"\underline{{{val_str}}}"
            if sig_worse:
                val_str += r"$^\dagger$"
            elif sig_better:
                val_str += r"$^*$"
            tex_cells.append(val_str)

        matrix_rows.append(csv_row)
        latex_lines.append(" & ".join(tex_cells) + r" \\")

    latex_lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]

    save_dir = Path("tables") / split
    save_dir.mkdir(parents=True, exist_ok=True)
    stem = f"{test_name}_{ds_name}_seed{run_seed}"

    pd.DataFrame(matrix_rows).to_csv(save_dir / f"{stem}_matrix.csv", index=False)
    (save_dir / f"{stem}_matrix.tex").write_text("\n".join(latex_lines) + "\n", encoding="utf-8")

    print(f"Baseline: {ref_run['run_id']} ({ref_run['accuracy'] * 100.0:.2f}%, m={len(others)})")
    print(f"Saved -> {save_dir / f'{stem}_matrix.tex'}")

    # --- 2. Testy czynnikowe: osobne rodziny dla Casing (m=8) i Expansion (m=8) ---
    for factor, meta in FACTOR_META.items():
        contrasts = [(a, b, ctx) for f, a, b, ctx in FACTOR_CONTRASTS if f == factor]
        factor_rows = []

        for model_key, feat, col_label in COL_ORDER:
            for state_a, state_b, context in contrasts:
                run_a = by_key[(model_key, feat, state_a)]
                run_b = by_key[(model_key, feat, state_b)]
                _check_aligned(run_a, run_b)
                p_raw = mcnemar_pvalue(run_a["y_true"], run_a["probs"], run_b["probs"])
                factor_rows.append({
                    "model_features": col_label,
                    "context": context,
                    "from": state_a,
                    "to": state_b,
                    "acc_from": run_a["accuracy"] * 100.0,
                    "acc_to": run_b["accuracy"] * 100.0,
                    "delta_pp": (run_b["accuracy"] - run_a["accuracy"]) * 100.0,
                    "p_raw": p_raw,
                })

        p_holm = holm_bonferroni([row["p_raw"] for row in factor_rows])
        for row, p_adj in zip(factor_rows, p_holm):
            row["p_holm"] = p_adj
            row["sig"] = (
                "↑" if p_adj < alpha and row["delta_pp"] > 0
                else "↓" if p_adj < alpha and row["delta_pp"] < 0
                else ""
            )

        factor_df = pd.DataFrame(factor_rows).sort_values(["model_features", "context"])
        csv_path = save_dir / f"{stem}_{meta['slug']}_effects.csv"
        tex_path = save_dir / f"{stem}_{meta['slug']}_effects.tex"

        factor_df.to_csv(csv_path, index=False)
        tex_path.write_text(
            _factor_table_latex(factor_df, factor, ds_name, run_seed, alpha),
            encoding="utf-8",
        )

        print(
            f"\n=== {factor} effects ({ds_name}, seed={run_seed}, "
            f"Holm-Bonferroni m={len(factor_rows)}) ==="
        )
        print(
            factor_df[["model_features", "context", "delta_pp", "p_raw", "p_holm", "sig"]].to_string(
                index=False
            )
        )
        print(f"Saved -> {tex_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", type=str, default="cv5")
    parser.add_argument("--test_name", type=str, default="cased_vs_uncased")
    parser.add_argument("--short_name", type=str, required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--baseline", type=str, default=None)
    parser.add_argument("--baseline_exp", type=str, default=None)
    parser.add_argument("--alpha", type=float, default=0.05)
    args = parser.parse_args()

    analyze_cased_vs_uncased(
        split=args.split,
        test_name=args.test_name,
        dataset=args.short_name,
        seed=args.seed,
        baseline=args.baseline,
        baseline_exp=args.baseline_exp,
        alpha=args.alpha,
    )