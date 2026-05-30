import argparse
from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt


def load_results(csv_paths):
    frames = []
    for path in csv_paths:
        path = Path(path)
        df = pd.read_csv(path)
        df["source_file"] = path.name
        frames.append(df)

    if not frames:
        raise ValueError("No CSV files provided.")

    df = pd.concat(frames, ignore_index=True)

    numeric_cols = [
        "rounds",
        "k",
        "requested_budget",
        "used_budget",
        "encryptions_per_sample",
        "n_total",
        "n_real",
        "n_random",
        "best_test_acc",
        "best_test_adv",
        "final_test_acc",
        "final_test_adv",
        "max_overfit_gap_train_minus_test_acc",
    ]

    for col in numeric_cols:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")

    return df


def add_budget_label(df):
    def to_label(x):
        if pd.isna(x):
            return "NA"
        x = int(x)
        # Works for powers of two.
        exponent = x.bit_length() - 1
        if 2**exponent == x:
            return rf"$2^{{{exponent}}}$"
        return str(x)

    df = df.copy()
    df["budget_label"] = df["requested_budget"].apply(to_label)
    return df


def summarize(df):
    group_cols = [
        "cipher",
        "representation",
        "rounds",
        "requested_budget",
        "budget_label",
        "model",
        "k",
    ]

    metric_cols = [
        "best_test_acc",
        "best_test_adv",
        "final_test_acc",
        "final_test_adv",
        "max_overfit_gap_train_minus_test_acc",
    ]

    existing_group_cols = [c for c in group_cols if c in df.columns]
    existing_metric_cols = [c for c in metric_cols if c in df.columns]

    summary = (
        df.groupby(existing_group_cols, dropna=False)[existing_metric_cols]
        .agg(["mean", "std", "count"])
        .reset_index()
    )

    summary.columns = [
        "_".join([x for x in col if x]).rstrip("_") if isinstance(col, tuple) else col
        for col in summary.columns
    ]

    return summary


def plot_accuracy_vs_k(summary, out_dir):
    """
    Figure 1:
    Shared-base accuracy vs k.
    One plot per cipher-round-model.
    Lines correspond to budgets.
    No shaded std background; clean line plot only.
    """
    out_dir = Path(out_dir)
    fig_dir = out_dir / "accuracy_vs_k"
    fig_dir.mkdir(parents=True, exist_ok=True)

    df = summary[summary["representation"] == "shared_base"].copy()

    for (cipher, rounds, model), sub in df.groupby(["cipher", "rounds", "model"]):
        plt.figure(figsize=(7, 5))

        for budget, bdf in sub.groupby("budget_label"):
            bdf = bdf.sort_values("k")

            plt.plot(
                bdf["k"],
                bdf["best_test_acc_mean"] * 100,
                marker="o",
                linewidth=2,
                markersize=6,
                label=f"Q={budget}",
            )

        plt.xlabel("Number of retained difference rows (k)")
        plt.ylabel("Best test accuracy (%)")
        plt.title(f"{cipher}, r={int(rounds)}, {model}: shared-base")
        plt.xticks(sorted(sub["k"].dropna().unique()))
        plt.grid(True, alpha=0.25)
        plt.legend()
        plt.tight_layout()

        fname = f"accuracy_vs_k_{cipher}_r{int(rounds)}_{model}.pdf"
        plt.savefig(fig_dir / fname)
        plt.savefig(fig_dir / fname.replace(".pdf", ".png"), dpi=300)
        plt.close()


def plot_overfit_gap_vs_k(summary, out_dir):
    """
    Figure 2:
    Overfitting gap vs k for MLP.
    Especially useful for hard rounds.
    """
    out_dir = Path(out_dir)
    fig_dir = out_dir / "overfit_gap_vs_k"
    fig_dir.mkdir(parents=True, exist_ok=True)

    df = summary[
        (summary["representation"] == "shared_base") & (summary["model"] == "mlp")
    ].copy()

    if "max_overfit_gap_train_minus_test_acc_mean" not in df.columns:
        print("No overfit gap column found. Skipping overfit plots.")
        return

    for (cipher, rounds), sub in df.groupby(["cipher", "rounds"]):
        plt.figure(figsize=(7, 5))

        for budget, bdf in sub.groupby("budget_label"):
            bdf = bdf.sort_values("k")
            plt.plot(
                bdf["k"],
                bdf["max_overfit_gap_train_minus_test_acc_mean"] * 100,
                marker="o",
                label=f"Q={budget}",
            )

        plt.xlabel("Number of retained difference rows (k)")
        plt.ylabel("Max train-test accuracy gap (%)")
        plt.title(f"{cipher}, r={int(rounds)}, MLP: overfitting gap")
        plt.xticks(sorted(sub["k"].dropna().unique()))
        plt.grid(True, alpha=0.3)
        plt.legend()
        plt.tight_layout()

        fname = f"overfit_gap_{cipher}_r{int(rounds)}_mlp.pdf"
        plt.savefig(fig_dir / fname)
        plt.savefig(fig_dir / fname.replace(".pdf", ".png"), dpi=300)
        plt.close()


def make_best_k_table(summary, out_dir):
    """
    Table/Figure 3:
    Best k per cipher-round-budget-model for shared_base.
    Saves CSV and LaTeX table.
    """
    out_dir = Path(out_dir)
    table_dir = out_dir / "tables"
    table_dir.mkdir(parents=True, exist_ok=True)

    df = summary[summary["representation"] == "shared_base"].copy()

    rows = []

    for (cipher, rounds, budget, model), sub in df.groupby(
        ["cipher", "rounds", "budget_label", "model"]
    ):
        sub = sub.sort_values("best_test_acc_mean", ascending=False)
        best = sub.iloc[0]

        # Baseline k=1
        baseline = sub[sub["k"] == 1]
        if len(baseline) > 0:
            k1_acc = baseline.iloc[0]["best_test_acc_mean"]
            gain = best["best_test_acc_mean"] - k1_acc
        else:
            k1_acc = None
            gain = None

        rows.append(
            {
                "cipher": cipher,
                "rounds": int(rounds),
                "budget": budget,
                "model": model,
                "best_k": int(best["k"]),
                "best_acc_percent": best["best_test_acc_mean"] * 100,
                "k1_acc_percent": None if k1_acc is None else k1_acc * 100,
                "gain_over_k1_percent_points": None if gain is None else gain * 100,
                "num_runs": int(best["best_test_acc_count"]),
            }
        )

    best_df = pd.DataFrame(rows)
    best_df = best_df.sort_values(["cipher", "rounds", "budget", "model"])

    best_df.to_csv(table_dir / "best_k_shared_base.csv", index=False)

    latex_path = table_dir / "best_k_shared_base.tex"
    with latex_path.open("w", encoding="utf-8") as f:
        f.write(
            best_df.to_latex(
                index=False,
                float_format="%.2f",
                caption="Best $k$ for the shared-base representation.",
                label="tab:best-k-shared-base",
            )
        )

    print("Saved best-k table:", table_dir / "best_k_shared_base.csv")
    print("Saved LaTeX table:", latex_path)


def plot_matched_cost_shared_vs_independent(summary, out_dir):
    """
    Figure 4:
    Shared-base vs independent-pairs matched-cost comparison.

    Matched pairs:
      shared k=3 vs independent k=2   -> 4 encryptions/sample
      shared k=7 vs independent k=4   -> 8 encryptions/sample

    This only works where both representations are present.
    """
    out_dir = Path(out_dir)
    fig_dir = out_dir / "matched_cost_control"
    fig_dir.mkdir(parents=True, exist_ok=True)

    matched_pairs = [
        ("shared k=3", "shared_base", 3),
        ("ind k=2", "independent_pairs", 2),
        ("shared k=7", "shared_base", 7),
        ("ind k=4", "independent_pairs", 4),
    ]

    # Only cipher/round/budget/model groups where both reps exist.
    for (cipher, rounds, budget, model), group in summary.groupby(
        ["cipher", "rounds", "budget_label", "model"]
    ):
        values = []
        labels = []

        for label, representation, k in matched_pairs:
            row = group[(group["representation"] == representation) & (group["k"] == k)]

            if len(row) == 0:
                continue

            labels.append(label)
            values.append(row.iloc[0]["best_test_acc_mean"] * 100)

        # Need all four bars for a clean matched-cost comparison.
        if len(values) != 4:
            continue

        plt.figure(figsize=(7, 5))
        plt.bar(labels, values)
        plt.ylabel("Best test accuracy (%)")
        plt.title(f"{cipher}, r={int(rounds)}, {model}, Q={budget}")
        plt.ylim(45, 100)
        plt.grid(axis="y", alpha=0.3)
        plt.tight_layout()

        fname = f"matched_cost_{cipher}_r{int(rounds)}_{model}_Q{budget.replace('$', '').replace('^', '').replace('{', '').replace('}', '')}.pdf"
        fname = fname.replace("\\", "").replace("/", "")
        plt.savefig(fig_dir / fname)
        plt.savefig(fig_dir / fname.replace(".pdf", ".png"), dpi=300)
        plt.close()


def main():
    parser = argparse.ArgumentParser(
        description="Create plots from training result CSV files."
    )

    parser.add_argument(
        "--csv",
        nargs="+",
        required=True,
        help="One or more result CSV files.",
    )

    parser.add_argument(
        "--out_dir",
        default="Figures",
        help="Output directory for figures and summary tables.",
    )

    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    df = load_results(args.csv)
    df = add_budget_label(df)

    # Save combined raw file.
    combined_path = out_dir / "combined_results.csv"
    df.to_csv(combined_path, index=False)
    print("Saved combined results:", combined_path)

    summary = summarize(df)

    summary_path = out_dir / "summary_mean_std.csv"
    summary.to_csv(summary_path, index=False)
    print("Saved summary:", summary_path)

    plot_accuracy_vs_k(summary, out_dir)
    plot_overfit_gap_vs_k(summary, out_dir)
    make_best_k_table(summary, out_dir)
    plot_matched_cost_shared_vs_independent(summary, out_dir)

    print("Done. Figures saved in:", out_dir)


if __name__ == "__main__":
    main()
