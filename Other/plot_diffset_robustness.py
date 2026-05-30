import argparse
from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt

DIFFSET_LABELS = {
    "DA": r"$D_A$",
    "DB": r"$D_B$",
    "DC": r"$D_C$",
}


def load_one(path: str, diffset_name: str) -> pd.DataFrame:
    df = pd.read_csv(path)
    df["diffset"] = diffset_name

    numeric_cols = [
        "rounds",
        "k",
        "requested_budget",
        "best_test_acc",
        "max_overfit_gap_train_minus_test_acc",
    ]

    for col in numeric_cols:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")

    return df


def main():
    parser = argparse.ArgumentParser(
        description="Plot robustness over different difference sets."
    )

    parser.add_argument("--da", required=True, help="CSV results for D_A")
    parser.add_argument("--db", required=True, help="CSV results for D_B")
    parser.add_argument("--dc", required=True, help="CSV results for D_C")

    parser.add_argument("--cipher", default="rectangle64")
    parser.add_argument("--rounds", type=int, default=5)
    parser.add_argument("--model", default="mlp")
    parser.add_argument("--budget", type=int, default=2**18)

    parser.add_argument("--out_dir", default="Figures/diffset_robustness")

    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    df = pd.concat(
        [
            load_one(args.da, "DA"),
            load_one(args.db, "DB"),
            load_one(args.dc, "DC"),
        ],
        ignore_index=True,
    )

    # Filter target experiment.
    sub = df[
        (df["cipher"] == args.cipher)
        & (df["representation"] == "shared_base")
        & (df["rounds"] == args.rounds)
        & (df["model"] == args.model)
        & (df["requested_budget"] == args.budget)
    ].copy()

    if sub.empty:
        print("No matching rows found.")
        print("Available ciphers:", sorted(df["cipher"].dropna().unique()))
        print("Available rounds:", sorted(df["rounds"].dropna().unique()))
        print("Available models:", sorted(df["model"].dropna().unique()))
        print("Available budgets:", sorted(df["requested_budget"].dropna().unique()))
        return

    summary = (
        sub.groupby(["diffset", "k"])["best_test_acc"]
        .agg(["mean", "std", "count"])
        .reset_index()
    )

    summary_path = (
        out_dir / f"diffset_robustness_{args.cipher}_r{args.rounds}_{args.model}.csv"
    )
    summary.to_csv(summary_path, index=False)
    print("Saved summary:", summary_path)

    plt.figure(figsize=(7, 5))

    for diffset, sdf in summary.groupby("diffset"):
        sdf = sdf.sort_values("k")

        plt.plot(
            sdf["k"],
            sdf["mean"] * 100,
            marker="o",
            linewidth=2,
            markersize=6,
            label=DIFFSET_LABELS.get(diffset, diffset),
        )

    plt.xlabel("Number of retained difference rows (k)")
    plt.ylabel("Best test accuracy (%)")
    plt.xticks(sorted(summary["k"].unique()))
    plt.grid(True, alpha=0.25)
    plt.legend(title="Difference set")
    plt.tight_layout()

    out_base = (
        out_dir
        / f"diffset_robustness_{args.cipher}_r{args.rounds}_{args.model}_Q{args.budget}"
    )

    plt.savefig(str(out_base) + ".pdf")
    plt.savefig(str(out_base) + ".png", dpi=300)
    plt.close()

    print("Saved plot:", str(out_base) + ".pdf")
    print("Saved plot:", str(out_base) + ".png")


if __name__ == "__main__":
    main()
