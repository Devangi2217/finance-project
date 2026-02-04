from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

import joblib
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


def train(data_path: Path, output_dir: Path) -> None:
    frame = pd.read_csv(data_path)
    if "Class" not in frame.columns:
        raise ValueError("Expected 'Class' column in dataset.")

    feature_names = [c for c in frame.columns if c != "Class"]
    x = frame[feature_names]
    y = frame["Class"].astype(int)

    x_train, x_test, y_train, y_test = train_test_split(
        x, y, test_size=0.2, stratify=y, random_state=42
    )

    model = Pipeline(
        steps=[
            ("scaler", StandardScaler()),
            (
                "clf",
                LogisticRegression(
                    max_iter=2000,
                    class_weight="balanced",
                    n_jobs=1,
                ),
            ),
        ]
    )
    model.fit(x_train, y_train)

    proba = model.predict_proba(x_test)[:, 1]
    preds = (proba >= 0.5).astype(int)

    metrics = {
        "roc_auc": roc_auc_score(y_test, proba),
        "pr_auc": average_precision_score(y_test, proba),
        "f1": f1_score(y_test, preds),
        "precision": precision_score(y_test, preds, zero_division=0),
        "recall": recall_score(y_test, preds, zero_division=0),
        "test_size": len(y_test),
    }

    output_dir.mkdir(parents=True, exist_ok=True)
    model_path = output_dir / "model.joblib"
    meta_path = output_dir / "metadata.json"

    joblib.dump(model, model_path)
    meta = {
        "feature_names": feature_names,
        "threshold": 0.5,
        "metrics": metrics,
        "trained_at": datetime.now(timezone.utc).isoformat(),
    }
    meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Train fraud detection model.")
    parser.add_argument(
        "--data",
        required=True,
        type=Path,
        help="Path to creditcard.csv",
    )
    parser.add_argument(
        "--output",
        default=Path(__file__).resolve().parents[1] / "models",
        type=Path,
        help="Output directory for model artifacts.",
    )
    args = parser.parse_args()
    train(args.data, args.output)


if __name__ == "__main__":
    main()
