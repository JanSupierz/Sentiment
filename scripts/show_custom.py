import argparse
import json
from collections import defaultdict
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D

from src.utils.load_runs import load_runs
from src.utils.ni_test import tango_noninferiority_test

MODEL_LABELS = {
    "lr": "Logistic Regression",
    "linear_svm": "Linear SVM",
}

TOKEN_STYLES = {
    "tokens_cased": {"label": "Cased", "color": "tab:purple"},
    "tokens_lower": {"label": "Uncased", "color": "tab:blue"},
    "tokens_filtered": {"label": "Filtered", "color": "tab:orange"},
    "tokens_lemmatized": {"label": "Lemmatized", "color": "tab:green"},
    "tokens_stemmed": {"label": "Stemmed", "color": "tab:red"},
}

# Row order: top -> bottom; Column order: left -> right
ROW_FEATURES = ["cBoW", "cTF-IDF"]
COL_MODELS = ["lr", "linear_svm"]


def _select_curve_safe_z(tok_runs: list[dict], ni_by_run: dict[str, dict]) -> float:
    """
    Fixed-sequence closed testing for a SINGLE tokenization curve:
    Walk Z upward from 0 and stop at the first Z where p_NI >= alpha.
    Strictly controls Type I error <= alpha.
    """
    z_safe = 0.0
    for r in tok_runs:
        z_val = float(r["Z-prunning"])
        if z_val <= 0.0:
            continue
        if not ni_by_run[r["run_id"]]["raw_safe"]:
            break
        z_safe = z_val
    return z_safe


def plot(
    results_dir: str | Path = "results/val/custom",
    save_dir: str | Path = "plots/val/",
    dataset: str | None = None,
    seed: int | None = None,
    alpha: float = 0.05,
    delta: float = 0.005,
) -> None:
    results_path = Path(results_dir)
    out_dir = Path(save_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    runs = load_runs(results_path)
    if dataset is not None:
        runs = [r for r in runs if r["dataset"] == dataset]
    if seed is not None:
        runs = [r for r in runs if r["seed"] == seed]
    if not runs:
        raise ValueError(f"No runs found for dataset={dataset}, seed={seed}")

    dataset = dataset or runs[0]["dataset"]
    seed = seed if seed is not None else runs[0]["seed"]

    all_z_values = sorted(
        {float(r["Z-prunning"]) for r in runs if r.get("Z-prunning") is not None}
    )
    step = (all_z_values[1] - all_z_values[0]) if len(all_z_values) > 1 else 1.0
    x_pad = 0.28 * step

    fig, axes = plt.subplots(2, 2, figsize=(12.2, 8.6), sharex=True, sharey=True)
    best_z_records: dict[str, dict] = {}

    print(
        f"\n=== Dataset: {dataset} | Seed: {seed} "
        f"(Per-Line Paired Non-Inferiority vs Z=0; delta={delta*100:.2f}%, alpha={alpha}) ==="
    )

    for row_idx, feat_name in enumerate(ROW_FEATURES):
        for col_idx, model_key in enumerate(COL_MODELS):
            ax = axes[row_idx, col_idx]
            model_label = MODEL_LABELS[model_key]

            ax.set_title(
                f"{model_label} — {feat_name}",
                fontsize=12.5,
                fontweight="bold",
                pad=8,
            )
            ax.grid(axis="y", linestyle=":", alpha=0.5, zorder=0)
            ax.set_xlim(all_z_values[0] - x_pad, all_z_values[-1] + x_pad)

            cat_runs = [
                r
                for r in runs
                if r["model"] == model_key
                and r.get("variant") == feat_name
                and r.get("Z-prunning") is not None
            ]

            if not cat_runs:
                ax.text(
                    0.5,
                    0.5,
                    "No data",
                    ha="center",
                    va="center",
                    transform=ax.transAxes,
                    color="gray",
                )
                continue

            runs_by_tok: dict[str, list[dict]] = defaultdict(list)
            for r in cat_runs:
                runs_by_tok[r["token_type"]].append(r)

            summary_lines = ["$Z_{\\mathrm{safe}}$ per line:"]
            print(f"\n  [{feat_name:7s} | {model_label}]")

            for tok, style in TOKEN_STYLES.items():
                if tok not in runs_by_tok:
                    continue

                color = style["color"]
                tok_runs = sorted(runs_by_tok[tok], key=lambda r: float(r["Z-prunning"]))

                base_run = next((r for r in tok_runs if float(r["Z-prunning"]) == 0.0), None)
                if base_run is None:
                    raise ValueError(
                        f"Missing Z=0 baseline for {model_key}/{feat_name}/{tok}"
                    )

                ni_by_run: dict[str, dict] = {}
                for r in tok_runs:
                    if r["run_id"] == base_run["run_id"]:
                        continue
                    if not np.array_equal(base_run["y_true"], r["y_true"]):
                        raise ValueError(
                            f"Mismatched true_label ordering in {model_key}/{feat_name}/{tok}: "
                            f"{base_run['run_id']} vs {r['run_id']}"
                        )
                    ni_by_run[r["run_id"]] = tango_noninferiority_test(
                        base_run["y_true"],
                        base_run["probs"],
                        r["probs"],
                        delta=delta,
                        alpha=alpha,
                    )

                z_safe = _select_curve_safe_z(tok_runs, ni_by_run)
                summary_lines.append(f"{style['label']}: {z_safe:g}")

                best_run = next(r for r in tok_runs if float(r["Z-prunning"]) == z_safe)
                best_z_records[f"{tok}|{feat_name}|{model_key}"] = {
                    "baseline_id": base_run["run_id"],
                    "best_id": best_run["run_id"],
                    "z_safe": z_safe,
                }

                # Split curve into proven-safe segment (solid) and post-cutoff segment (dashed)
                safe_seg = [r for r in tok_runs if float(r["Z-prunning"]) <= z_safe]
                unsafe_seg = [r for r in tok_runs if float(r["Z-prunning"]) >= z_safe]

                if len(safe_seg) >= 2:
                    ax.plot(
                        [float(r["Z-prunning"]) for r in safe_seg],
                        [r["accuracy"] for r in safe_seg],
                        color=color,
                        linestyle="-",
                        linewidth=2.1,
                        alpha=0.92,
                        zorder=2.5,
                    )
                if len(unsafe_seg) >= 2:
                    ax.plot(
                        [float(r["Z-prunning"]) for r in unsafe_seg],
                        [r["accuracy"] for r in unsafe_seg],
                        color=color,
                        linestyle="--",
                        linewidth=1.5,
                        alpha=0.52,
                        zorder=2.0,
                    )

                for r in tok_runs:
                    z_val = float(r["Z-prunning"])
                    if r["run_id"] == base_run["run_id"]:
                        ax.plot(
                            z_val,
                            r["accuracy"],
                            marker="s",
                            markersize=6.5,
                            markerfacecolor=color,
                            markeredgecolor="black",
                            markeredgewidth=0.85,
                            linestyle="None",
                            zorder=4.5,
                        )
                        print(
                            f"    [{style['label']:10s} | Z_safe={z_safe:g}] "
                            f"Z={z_val:<4g} | acc={r['accuracy']:.4f} | BASELINE (Z=0)"
                        )
                        continue

                    st = ni_by_run[r["run_id"]]
                    if z_val <= z_safe:
                        ax.plot(
                            z_val,
                            r["accuracy"],
                            marker="o",
                            markersize=6.4,
                            markerfacecolor=color,
                            markeredgecolor="white",
                            markeredgewidth=0.75,
                            linestyle="None",
                            zorder=4.2,
                        )
                        tag = "SAFE"
                    else:
                        ax.plot(
                            z_val,
                            r["accuracy"],
                            marker="X",
                            markersize=8.2,
                            markerfacecolor="white",
                            markeredgecolor=color,
                            markeredgewidth=1.5,
                            linestyle="None",
                            zorder=5.0,
                        )
                        tag = "STOPPED" if st["raw_safe"] else "NOT SAFE"

                    print(
                        f"    [{style['label']:10s} | Z_safe={z_safe:g}] "
                        f"Z={z_val:<4g} | acc={r['accuracy']:.4f} | "
                        f"d_acc={st['acc_change']*100:+.2f}% | "
                        f"UCB95_loss={st['ucb_loss']*100:+.2f}% | "
                        f"p_NI={st['p_ni']:.4f} ({tag})"
                    )

            # Compact per-panel summary box (bottom-left whitespace)
            ax.text(
                0.025,
                0.04,
                "\n".join(summary_lines),
                transform=ax.transAxes,
                ha="left",
                va="bottom",
                fontsize=8.6,
                linespacing=1.28,
                color="#222222",
                bbox=dict(
                    boxstyle="round,pad=0.35",
                    facecolor="white",
                    edgecolor="#cccccc",
                    alpha=0.92,
                    linewidth=0.85,
                ),
                zorder=6,
            )

    for ax in axes[1, :]:
        ax.set_xticks(all_z_values)
        ax.set_xticklabels([f"{z:g}" for z in all_z_values], fontsize=10.5)
        ax.set_xlabel("Z-score pruning threshold ($Z$)", fontsize=11.5, fontweight="bold")

    for ax in axes[:, 0]:
        ax.set_ylabel("Validation Accuracy", fontsize=11.5, fontweight="bold")

    plt.tight_layout(rect=[0.0, 0.145, 1.0, 0.99])

    token_handles = [
        Line2D([0], [0], color=s["color"], lw=2.3, linestyle="-", label=s["label"])
        for s in TOKEN_STYLES.values()
    ]

    delta_pct = delta * 100.0
    stat_handles = [
        Line2D(
            [0],
            [0],
            color="black",
            linestyle="None",
            marker="s",
            markersize=6.5,
            markerfacecolor="dimgray",
            markeredgecolor="black",
            markeredgewidth=0.85,
            label="Baseline ($Z=0$)",
        ),
        Line2D(
            [0],
            [0],
            color="dimgray",
            linestyle="-",
            lw=2.1,
            marker="o",
            markersize=6.2,
            markerfacecolor="dimgray",
            markeredgecolor="white",
            markeredgewidth=0.7,
            label=f"Proven safe ($p_{{\\mathrm{{NI}}}} < {alpha}$, $\\delta={delta_pct:g}\\%$)",
        ),
        Line2D(
            [0],
            [0],
            color="dimgray",
            linestyle="--",
            lw=1.5,
            alpha=0.7,
            marker="X",
            markersize=8.0,
            markerfacecolor="white",
            markeredgecolor="black",
            markeredgewidth=1.4,
            label=f"Not proven safe ($p_{{\\mathrm{{NI}}}} \\geq {alpha}$ or post-cutoff)",
        ),
    ]

    leg_tokens = fig.legend(
        handles=token_handles,
        title="Token Type",
        loc="upper center",
        bbox_to_anchor=(0.5, 0.132),
        ncol=len(token_handles),
        frameon=False,
        fontsize=10.0,
        title_fontsize=10.5,
        columnspacing=1.5,
        handletextpad=0.5,
        handlelength=1.8,
    )
    leg_stats = fig.legend(
        handles=stat_handles,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.058),
        ncol=len(stat_handles),
        frameon=False,
        fontsize=9.6,
        columnspacing=1.5,
        handletextpad=0.5,
        handlelength=2.2,
    )
    leg_tokens.get_title().set_fontweight("bold")

    out_image = out_dir / f"custom_ni_{dataset}_seed{seed}.pdf"
    fig.savefig(
        out_image,
        bbox_inches="tight",
        bbox_extra_artists=(leg_tokens, leg_stats),
        pad_inches=0.12,
    )
    plt.close(fig)
    print(f"\nSaved plot -> {out_image}")

    best_z_dir = results_path / "best_z"
    best_z_dir.mkdir(parents=True, exist_ok=True)
    json_path = best_z_dir / f"custom_ni_{dataset}_seed{seed}.json"
    json_path.write_text(
        json.dumps(best_z_records, indent=2) + "\n",
        encoding="utf-8",
    )
    print(f"Saved best Z -> {json_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--results_dir", type=str, default="results/val/custom")
    parser.add_argument("--save_dir", type=str, default="plots/val/")
    parser.add_argument("--short_name", type=str, default=None)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--alpha", type=float, default=0.05)
    parser.add_argument("--delta", type=float, default=0.005)
    args = parser.parse_args()

    plot(
        results_dir=args.results_dir,
        save_dir=args.save_dir,
        dataset=args.short_name,
        seed=args.seed,
        alpha=args.alpha,
        delta=args.delta,
    )