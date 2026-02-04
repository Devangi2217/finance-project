from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd


def main() -> None:
    parser = argparse.ArgumentParser(description="Visualize fraud score outputs.")
    parser.add_argument("--data", required=True, type=Path, help="Path to fraud_scores.csv")
    parser.add_argument(
        "--output",
        default=Path(__file__).resolve().parents[1] / "outputs",
        type=Path,
        help="Output directory for charts",
    )
    args = parser.parse_args()

    df = pd.read_csv(args.data)
    if "score" not in df.columns or "label" not in df.columns:
        raise ValueError("Expected columns: score, label")

    args.output.mkdir(parents=True, exist_ok=True)

    plt.figure(figsize=(7, 4))
    plt.hist(df["score"], bins=30, color="#d46a2d", edgecolor="#3a3a3a")
    plt.title("Fraud Score Distribution")
    plt.xlabel("Score")
    plt.ylabel("Count")
    plt.tight_layout()
    plt.savefig(args.output / "score_distribution.png", dpi=160)
    plt.close()

    counts = df["label"].value_counts().reindex([0, 1]).fillna(0)
    plt.figure(figsize=(5, 4))
    plt.bar(["Non-Fraud", "Fraud"], counts, color=["#1f6f8b", "#d46a2d"])
    plt.title("Fraud vs Non-Fraud")
    plt.ylabel("Count")
    plt.tight_layout()
    plt.savefig(args.output / "fraud_counts.png", dpi=160)
    plt.close()


if __name__ == "__main__":
    main()
