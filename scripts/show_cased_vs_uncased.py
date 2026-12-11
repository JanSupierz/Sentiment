import argparse
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

from src.utils.load_runs import load_runs
from src.utils.mcnemar import holm_bonferroni, mcnemar_pvalue


MODEL_STYLES = {
    "linear_svm": {"label": "Linear SVM", "color": "tab:blue"},
    "lr": {"label": "Logistic Regression", "color": "tab:orange"},
}

FEATURE_STYLES = {
    "BoW": {"linestyle": "--", "marker": "s"},
    "TF-IDF": {"linestyle": "-", "marker": "o"},
}

DATASET_NAME = {
    "imdb": "IMDb",
    "rt": "Rotten Tomatoes",
    "yelp": "Yelp Polarity",
}


def show(
    results_dir: str | Path = "results/val/cased_vs_uncased",
    dataset: str | None = None,
    seed: int | None = None,
    alpha: float = 0.05,
) -> list[Path]:
    base_dir = Path(results_dir)
    save_dir = Path("plots/val/")
    save_dir.mkdir(parents=True, exist_ok=True)

    runs = load_runs(base_dir)
    if not runs:
        raise FileNotFoundError(f"No settings JSON files found in {base_dir / 'settings'}")

    groups = sorted({(k[0], k[1]) for k in runs})
    if dataset is not None:
        groups = [g for g in groups if g[0] == dataset]
    if seed is not None:
        groups = [g for g in groups if g[1] == seed]

    saved_paths: list[Path] = []

    for ds_name, run_seed in groups:
        fig, axes = plt.subplots(1, 2, figsize=(11, 5.5), sharey=True)
        columns = [
            (axes[0], False, "Cased"),
            (axes[1], True, "Uncased"),
        ]

        # Pass 1: set up axes and collect all pairs + raw McNemar p-values
        pairs = []
        for ax, is_lower, col_title in columns:
            ax.set_title(col_title, fontsize=12, fontweight="bold")
            ax.set_xticks([0, 1])
            ax.set_xticklabels(["Clean", "Expanded"], fontsize=11)
            ax.set_xlim(-0.25, 1.25)
            ax.grid(axis="y", linestyle=":", alpha=0.5)

            for model_key, style in MODEL_STYLES.items():
                for feature_name, feat_style in FEATURE_STYLES.items():
                    clean_run = runs.get((ds_name, run_seed, is_lower, model_key, feature_name, "text_clean"))
                    exp_run = runs.get((ds_name, run_seed, is_lower, model_key, feature_name, "text_expanded"))

                    if clean_run is None or exp_run is None:
                        continue

                    raw_p = mcnemar_pvalue(
                        clean_run["y_true"],
                        clean_run["probs"],
                        exp_run["probs"],
                    )
                    pairs.append({
                        "ax": ax,
                        "is_lower": is_lower,
                        "style": style,
                        "feature_name": feature_name,
                        "feat_style": feat_style,
                        "clean_run": clean_run,
                        "exp_run": exp_run,
                        "raw_p": raw_p,
                    })

        # Adjust across all pairs in this figure at once
        adj_pvals = holm_bonferroni([p["raw_p"] for p in pairs])

        print(f"\n=== Dataset: {ds_name} | Seed: {run_seed} (m={len(pairs)} pairs, Holm-adjusted) ===")

        # Pass 2: plot using Holm-adjusted p-values
        for item, p_adj in zip(pairs, adj_pvals):
            is_sig = p_adj < alpha
            style = item["style"]
            feat_style = item["feat_style"]
            clean_run = item["clean_run"]
            exp_run = item["exp_run"]

            item["ax"].plot(
                [0, 1],
                [clean_run["accuracy"], exp_run["accuracy"]],
                color=style["color"],
                linestyle=feat_style["linestyle"],
                linewidth=3.0 if is_sig else 1.2,
                alpha=1.0 if is_sig else 0.55,
                marker=feat_style["marker"],
                markersize=7 if is_sig else 5,
            )

            sig_mark = "*" if is_sig else " "
            case_str = "lower" if item["is_lower"] else "cased"
            print(
                f"  [{case_str:5s}] {style['label']:19s} | {item['feature_name']:6s} | "
                f"clean={clean_run['accuracy']:.4f} -> expanded={exp_run['accuracy']:.4f} | "
                f"p_raw={item['raw_p']:.4f} | p_adj={p_adj:.4f} {sig_mark}"
            )

        axes[0].set_ylabel("Accuracy", fontsize=11)

        display_ds = DATASET_NAME.get(ds_name, ds_name.upper())
        fig.suptitle(
            f"Cased vs. Uncased — {display_ds} (seed={run_seed})",
            fontsize=13,
            fontweight="bold",
            y=0.97,
        )
        plt.tight_layout(rect=[0, 0.10, 1, 0.94])

        model_handles = [
            Line2D([0], [0], color="tab:blue", lw=2.2, label="Linear SVM"),
            Line2D([0], [0], color="tab:orange", lw=2.2, label="Logistic Regression"),
        ]
        feature_handles = [
            Line2D([0], [0], color="black", lw=1.6, linestyle="--", marker="s", markersize=4.5, label="BoW"),
            Line2D([0], [0], color="black", lw=1.6, linestyle="-", marker="o", markersize=4.5, label="TF-IDF"),
        ]

        has_sig = any(p < alpha for p in adj_pvals)
        has_unsig = any(p >= alpha for p in adj_pvals)

        sig_handles = []
        if has_sig:
            sig_handles.append(
                Line2D([0], [0], color="black", lw=3.0, label=f"Significant (p < {alpha})")
            )
        if has_unsig:
            sig_handles.append(
                Line2D([0], [0], color="black", lw=1.2, alpha=0.55, label=f"Not significant (p \u2265 {alpha})")
            )

        legend_kwargs = dict(
            loc="upper left",
            bbox_to_anchor=(0.0, 0.09),
            frameon=False,
            columnspacing=1.2,
            handletextpad=0.5,
        )

        legends = [
            fig.legend(handles=model_handles, title="Models", ncol=2, handlelength=1.8, **legend_kwargs),
            fig.legend(
                handles=feature_handles,
                title="Features",
                ncol=2,
                numpoints=2,
                handlelength=3.0,
                **legend_kwargs,
            ),
        ]
        if sig_handles:
            legends.append(
                fig.legend(
                    handles=sig_handles,
                    title="Clean → Expanded (McNemar, Holm)",
                    ncol=len(sig_handles),
                    handlelength=1.8,
                    **legend_kwargs,
                )
            )

        for leg in legends:
            leg.get_title().set_fontweight("bold")

        # Measure rendered boxes and distribute equal gaps across the plot span
        fig.canvas.draw()
        inv_trans = fig.transFigure.inverted()
        bboxes = [leg.get_window_extent().transformed(inv_trans) for leg in legends]
        widths = [b.width for b in bboxes]
        offsets = [b.x0 for b in bboxes]

        x_start = axes[0].get_position().x0
        x_end = axes[-1].get_position().x1

        if len(legends) > 1:
            gap = (x_end - x_start - sum(widths)) / (len(legends) - 1)
            curr_x = x_start
            for leg, w, off_x in zip(legends, widths, offsets):
                leg.set_bbox_to_anchor((curr_x - off_x, 0.09), transform=fig.transFigure)
                curr_x += w + gap
        else:
            curr_x = x_start + (x_end - x_start - widths[0]) / 2
            legends[0].set_bbox_to_anchor((curr_x - offsets[0], 0.09), transform=fig.transFigure)

        out_path = save_dir / f"cased_vs_uncased_{ds_name}_seed{run_seed}.png"
        fig.savefig(out_path, dpi=300, bbox_inches="tight")
        plt.close(fig)
        saved_paths.append(out_path)
        print(f"Saved plot -> {out_path}")

    return saved_paths


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--short_name", type=str, required=True)
    parser.add_argument("--seed", type=int, required=True)
    args = parser.parse_args()

    show(dataset=args.short_name, seed=args.seed)