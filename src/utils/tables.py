import re
from pathlib import Path

import pandas as pd
from IPython.display import Markdown, display

_MODEL_GROUP_NAMES = {
    "SVM": "Linear SVM",
    "LR": "Logistic Regression",
}


def _escape_latex(text: str) -> str:
    replacements = {
        "\\": r"\textbackslash{}",
        "&": r"\&",
        "%": r"\%",
        "$": r"\$",
        "#": r"\#",
        "_": r"\_",
        "{": r"\{",
        "}": r"\}",
    }
    for old, new in replacements.items():
        text = text.replace(old, new)
    return text


def _get_baseline_mask(df: pd.DataFrame) -> pd.Series:
    if "is_baseline" in df.columns:
        return df["is_baseline"].fillna(False).astype(bool)
    return df["rank"].astype(int) == 1


def _split_matrix_header(col: str) -> tuple[str, str]:
    m = re.match(r"^(.+?)\s*\((.+)\)$", col)
    if not m:
        return ("", col)
    group, sub = m.group(1).strip(), m.group(2).strip()
    return (_MODEL_GROUP_NAMES.get(group, group), sub)


def format_table(csv_path: str | Path, alpha: float = 0.05) -> pd.DataFrame:
    """Load a saved CSV table and format columns for human reading."""
    df = pd.read_csv(csv_path)
    is_base_mask = _get_baseline_mask(df)
    baseline_acc = float(
        df.loc[is_base_mask, "accuracy"].iloc[0]
        if is_base_mask.any()
        else df.loc[df["rank"] == 1, "accuracy"].iloc[0]
    )

    sig_col = []
    pval_col = []
    for is_base, (_, row) in zip(is_base_mask, df.iterrows()):
        if is_base:
            sig_col.append("—")
            pval_col.append("—")
            continue

        p = row["p_value"]
        if pd.isna(p):
            sig_col.append("")
            pval_col.append("—")
        else:
            if p < alpha and row["accuracy"] > baseline_acc:
                sig_col.append("↑")
            elif p < alpha and row["accuracy"] < baseline_acc:
                sig_col.append("↓")
            else:
                sig_col.append("")
            pval_col.append("< 0.001" if p < 0.001 else f"{p:.4f}")

    return pd.DataFrame({
        "#": df["rank"].astype(int),
        "Text": df["text"],
        "Features": df["features"],
        "Model": df["model"],
        "Accuracy": df["accuracy"].map(lambda x: f"{x:.4f}"),
        "Sig.": sig_col,
        "p-value": pval_col,
    })

def display_all(
    split: str = "val",
    test_name: str | None = None,
    alpha: float = 0.05,
    tables_root: str | Path = "tables",
):
    """Display all saved CSV tables for a split (optionally filtered by test_name)."""
    folder = Path(tables_root) / split
    pattern = f"{test_name}_*.csv" if test_name else "*.csv"
    paths = sorted(folder.glob(pattern))

    if not paths:
        raise FileNotFoundError(f"No CSV tables matching '{pattern}' in {folder}")

    for path in paths:
        display_table(path, alpha=alpha)


def to_latex(
    csv_path: str | Path,
    caption: str = "",
    label: str = "",
    alpha: float = 0.05,
    save_tex: bool = True,
) -> str:
    """Convert a saved CSV table to a booktabs LaTeX table on demand."""
    csv_path = Path(csv_path)
    df = pd.read_csv(csv_path)
    is_base_mask = _get_baseline_mask(df)
    baseline_acc = float(
        df.loc[is_base_mask, "accuracy"].iloc[0]
        if is_base_mask.any()
        else df.loc[df["rank"] == 1, "accuracy"].iloc[0]
    )

    lines = [
        r"\begin{table}[htbp]",
        r"\centering",
        f"\\caption{{{caption}}}" if caption else "",
        f"\\label{{{label}}}" if label else "",
        r"\begin{tabular}{rlllccc}",
        r"\toprule",
        r"\# & Text & Features & Model & Accuracy & Sig. & $p$-value \\",
        r"\midrule",
    ]

    for is_base, (_, row) in zip(is_base_mask, df.iterrows()):
        is_best = int(row["rank"]) == 1
        acc_str = f"\\textbf{{{row['accuracy']:.4f}}}" if is_best else f"{row['accuracy']:.4f}"
        text_str = _escape_latex(str(row["text"]))
        feat_str = _escape_latex(str(row["features"]))
        model_str = _escape_latex(str(row["model"]))

        if is_base:
            sig_str, p_str = "---", "---"
            if not is_best:
                text_str = f"\\textit{{{text_str}}}"
                feat_str = f"\\textit{{{feat_str}}}"
                model_str = f"\\textit{{{model_str}}}"
                acc_str = f"\\textit{{{acc_str}}}"
        else:
            p = row["p_value"]
            if pd.isna(p):
                sig_str, p_str = "", "---"
            else:
                if p < alpha and row["accuracy"] > baseline_acc:
                    sig_str = r"$\uparrow$"
                elif p < alpha and row["accuracy"] < baseline_acc:
                    sig_str = r"$\downarrow$"
                else:
                    sig_str = ""
                p_str = r"$< 0.001$" if p < 0.001 else f"{p:.4f}"

        lines.append(
            f"{int(row['rank'])} & {text_str} & {feat_str} & "
            f"{model_str} & {acc_str} & {sig_str} & {p_str} \\\\"
        )

    lines.extend([r"\bottomrule", r"\end{tabular}", r"\end{table}"])
    latex_str = "\n".join(line for line in lines if line)

    if save_tex:
        tex_path = csv_path.with_suffix(".tex")
        tex_path.write_text(latex_str + "\n", encoding="utf-8")
        print(f"Saved LaTeX -> {tex_path}")

    return latex_str

def display_matrix(
    csv_path: str | Path,
    alpha: float = 0.05,
    title: str | None = None,
    show_p: bool = False,
):
    """Display a 4x4 *_matrix.csv table with Elsevier-style formatting in Jupyter."""
    csv_path = Path(csv_path)
    df = pd.read_csv(csv_path)

    val_cols = [c for c in df.columns if c != "Preprocessing" and not c.endswith(" p_holm")]

    # Faktyczne globalne maksimum w tabeli
    stacked = df[val_cols].stack()
    global_best_pos = stacked.idxmax()  # (row_idx, col_name)

    # Punkt odniesienia (baseline ma p_holm == NaN; fallback na global best)
    ref_pos = None
    ref_val = None
    for col in val_cols:
        p_col = f"{col} p_holm"
        if p_col in df.columns:
            na_idx = df.index[df[p_col].isna()].tolist()
            if na_idx:
                ref_pos = (na_idx[0], col)
                ref_val = float(df.loc[na_idx[0], col])
                break
    if ref_pos is None:
        ref_pos = global_best_pos
        ref_val = float(df.loc[global_best_pos])

    col_best_idx = {col: int(df[col].idxmax()) for col in val_cols}

    formatted = {("", "Text Preprocessing"): df["Preprocessing"].tolist()}
    css = {("", "Text Preprocessing"): ["text-align: left"] * len(df)}

    for col in val_cols:
        p_col = f"{col} p_holm"
        header = _split_matrix_header(col)
        cells, cell_css = [], []

        for idx, row in df.iterrows():
            val = float(row[col])
            p = row[p_col] if p_col in df.columns else float("nan")
            is_global_best = global_best_pos == (idx, col)
            is_col_best = (not is_global_best) and (idx == col_best_idx[col])
            is_ref = ref_pos == (idx, col)

            sig_worse = (not is_ref) and pd.notna(p) and (p < alpha) and (val < ref_val)
            sig_better = (not is_ref) and pd.notna(p) and (p < alpha) and (val > ref_val)

            marker = "†" if sig_worse else ("*" if sig_better else "")
            text = f"{val:.2f}{marker}"
            if show_p and pd.notna(p):
                p_txt = "<0.001" if p < 0.001 else f"{p:.3f}"
                text += f" ({p_txt})"
            cells.append(text)

            styles = ["text-align: center"]
            if is_global_best:
                styles.append("font-weight: bold")
            elif is_col_best:
                styles.append("text-decoration: underline")
            cell_css.append("; ".join(styles))

        formatted[header] = cells
        css[header] = cell_css

    view = pd.DataFrame(formatted)
    view.columns = pd.MultiIndex.from_tuples(view.columns)
    style_df = pd.DataFrame(css, index=view.index)
    style_df.columns = view.columns

    display(Markdown(f"#### {title or csv_path.stem}"))
    styler = (
        view.style
        .hide(axis="index")
        .apply(lambda _: style_df, axis=None)
        .set_table_styles([
            {"selector": "th.col_heading.level0", "props": [("text-align", "center")]},
            {"selector": "th.col_heading.level1", "props": [("text-align", "center")]},
            {"selector": "th.col_heading.level1.col0", "props": [("text-align", "left")]},
        ])
    )
    display(styler)
    display(Markdown(
        f"*Accuracy (%). **Bold** = best overall, <u>underline</u> = best per column, "
        f"† / \\* = significantly worse / better than reference (Holm–Bonferroni McNemar, $p < {alpha}$).*"
    ))


def display_factor_effects(
    csv_path: str | Path,
    alpha: float = 0.05,
    title: str | None = None,
):
    """Display *_effects.csv (paired ceteris paribus contrasts) in Jupyter."""
    csv_path = Path(csv_path)
    df = pd.read_csv(csv_path)

    view = pd.DataFrame({
        "Model / Features": df["model_features"],
        "Context": df["context"],
        "Acc. (%)": [f"{a:.2f} → {b:.2f}" for a, b in zip(df["acc_from"], df["acc_to"])],
        "Δ (p.p.)": df["delta_pp"].map(lambda x: f"{x:+.2f}"),
        "p (raw)": df["p_raw"].map(lambda p: "< 0.001" if p < 0.001 else f"{p:.4f}"),
        "p (Holm)": df["p_holm"].map(lambda p: "< 0.001" if p < 0.001 else f"{p:.4f}"),
        "Sig.": df["sig"].fillna(""),
    })

    sig_idx = view.index[df["p_holm"] < alpha].tolist()

    display(Markdown(f"#### {title or csv_path.stem}"))
    styler = (
        view.style
        .hide(axis="index")
        .set_properties(subset=["Model / Features", "Context"], **{"text-align": "left"})
        .set_properties(subset=["Acc. (%)", "Δ (p.p.)", "p (raw)", "p (Holm)", "Sig."], **{"text-align": "center"})
        .set_table_styles([{"selector": "th", "props": [("text-align", "left")]}])
    )
    if sig_idx:
        styler = styler.set_properties(
            subset=pd.IndexSlice[sig_idx, :],
            **{"font-weight": "bold"},
        )
    display(styler)


def display_table(csv_path: str | Path, alpha: float = 0.05, title: str | None = None):
    """Display a single saved CSV table with styling inside Jupyter."""
    csv_path = Path(csv_path)
    df = pd.read_csv(csv_path)

    if "Preprocessing" in df.columns:
        return display_matrix(csv_path, alpha=alpha, title=title)
    if {"model_features", "delta_pp", "p_holm"}.issubset(df.columns):
        return display_factor_effects(csv_path, alpha=alpha, title=title)

    view = format_table(csv_path, alpha=alpha)

    is_base_mask = _get_baseline_mask(df)
    best_idx = view.index[df["rank"].astype(int) == 1].tolist()
    carried_base_idx = view.index[is_base_mask & (df["rank"].astype(int) != 1)].tolist()

    display(Markdown(f"#### {title or csv_path.stem}"))
    styler = (
        view.style
        .hide(axis="index")
        .set_properties(subset=["Text", "Features", "Model"], **{"text-align": "left"})
        .set_properties(subset=["Sig."], **{"text-align": "center"})
        .set_properties(subset=pd.IndexSlice[best_idx, ["Accuracy"]], **{"font-weight": "bold"})
        .set_table_styles([{"selector": "th", "props": [("text-align", "left")]}])
    )
    if carried_base_idx:
        styler = styler.set_properties(
            subset=pd.IndexSlice[carried_base_idx, :],
            **{"font-style": "italic"},
        )

    display(styler)


def display_small_groups(csv_path: str | Path, alpha: float = 0.05):
    """Display *_effects.csv as 4 separate small tables (one per model/feature group)."""
    df = pd.read_csv(csv_path)

    for group_name in ["SVM (TF-IDF)", "SVM (BoW)", "LR (TF-IDF)", "LR (BoW)"]:
        sub = df[df["model_features"] == group_name].sort_values("context")
        if sub.empty:
            continue

        view = pd.DataFrame({
            "Comparison": [f"{a} → {b}" for a, b in zip(sub["from"], sub["to"])],
            "Acc. (%)": [f"{a:.2f} → {b:.2f}" for a, b in zip(sub["acc_from"], sub["acc_to"])],
            "Δ (p.p.)": sub["delta_pp"].map(lambda x: f"{x:+.2f}"),
            "p (raw)": sub["p_raw"].map(lambda p: "< 0.001" if p < 0.001 else f"{p:.4f}"),
            "p (Holm)": sub["p_holm"].map(lambda p: "< 0.001" if p < 0.001 else f"{p:.4f}"),
            "Sig.": sub["sig"].fillna(""),
        }).reset_index(drop=True)

        sig_idx = view.index[sub["p_holm"].to_numpy() < alpha].tolist()

        display(Markdown(f"#### {group_name}"))
        styler = (
            view.style
            .hide(axis="index")
            .set_properties(subset=["Comparison"], **{"text-align": "left"})
            .set_properties(subset=["Acc. (%)", "Δ (p.p.)", "p (raw)", "p (Holm)", "Sig."], **{"text-align": "center"})
            .set_table_styles([{"selector": "th", "props": [("text-align", "left")]}])
        )
        if sig_idx:
            styler = styler.set_properties(
                subset=pd.IndexSlice[sig_idx, :],
                **{"font-weight": "bold"},
            )
        display(styler)