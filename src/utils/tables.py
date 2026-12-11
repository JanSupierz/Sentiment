from pathlib import Path

import pandas as pd
from IPython.display import Markdown, display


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


def format_table(csv_path: str | Path, alpha: float = 0.05) -> pd.DataFrame:
    """Load a saved CSV table and format columns for human reading."""
    df = pd.read_csv(csv_path)
    baseline_acc = float(df.loc[df["rank"] == 1, "accuracy"].iloc[0])

    def _fmt_sig(row) -> str:
        if int(row["rank"]) == 1:
            return "—"
        if pd.notna(row["p_value"]) and row["p_value"] < alpha and row["accuracy"] < baseline_acc:
            return "↓"
        return ""

    def _fmt_pval(row) -> str:
        if int(row["rank"]) == 1 or pd.isna(row["p_value"]):
            return "—"
        return "< 0.001" if row["p_value"] < 0.001 else f"{row['p_value']:.4f}"

    return pd.DataFrame({
        "#": df["rank"].astype(int),
        "Text": df["text"],
        "Features": df["features"],
        "Model": df["model"],
        "Accuracy": df["accuracy"].map(lambda x: f"{x:.4f}"),
        "Sig.": df.apply(_fmt_sig, axis=1),
        "p-value": df.apply(_fmt_pval, axis=1),
    })


def display_table(csv_path: str | Path, alpha: float = 0.05, title: str | None = None):
    """Display a single saved CSV table with styling inside Jupyter."""
    csv_path = Path(csv_path)
    view = format_table(csv_path, alpha=alpha)

    display(Markdown(f"#### {title or csv_path.stem}"))
    styler = (
        view.style
        .hide(axis="index")
        .set_properties(subset=["Text", "Features", "Model"], **{"text-align": "left"})
        .set_properties(subset=["Sig."], **{"text-align": "center"})
        .set_properties(subset=pd.IndexSlice[0, ["Accuracy"]], **{"font-weight": "bold"})
        .set_table_styles([{"selector": "th", "props": [("text-align", "left")]}])
    )
    display(styler)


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
    baseline_acc = float(df.loc[df["rank"] == 1, "accuracy"].iloc[0])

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

    for _, row in df.iterrows():
        is_base = int(row["rank"]) == 1
        acc_str = f"\\textbf{{{row['accuracy']:.4f}}}" if is_base else f"{row['accuracy']:.4f}"

        if is_base:
            sig_str, p_str = "---", "---"
        else:
            is_sig_worse = (
                pd.notna(row["p_value"])
                and row["p_value"] < alpha
                and row["accuracy"] < baseline_acc
            )
            sig_str = r"$\downarrow$" if is_sig_worse else ""
            p_str = r"$< 0.001$" if row["p_value"] < 0.001 else f"{row['p_value']:.4f}"

        lines.append(
            f"{int(row['rank'])} & {_escape_latex(str(row['text']))} & {_escape_latex(str(row['features']))} & "
            f"{_escape_latex(str(row['model']))} & {acc_str} & {sig_str} & {p_str} \\\\"
        )

    lines.extend([r"\bottomrule", r"\end{tabular}", r"\end{table}"])
    latex_str = "\n".join(line for line in lines if line)

    if save_tex:
        tex_path = csv_path.with_suffix(".tex")
        tex_path.write_text(latex_str + "\n", encoding="utf-8")
        print(f"Saved LaTeX -> {tex_path}")

    return latex_str