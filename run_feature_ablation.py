"""
Block B8: feature ablation on phase-locked data.
"""

from __future__ import annotations

import csv
import json
from datetime import datetime
from pathlib import Path

import numpy as np

from experiment_utils import materialize_feature_variant
from phase_config import load_config
from pretrain_eval import pretrain_and_evaluate


VARIANTS = {
    "d+l+dt": "signal_3d",
    "d+l+dt+proto+flags": "full_6d",
    "d+l+proto+flags": "no_timing",
}


def run_feature_ablation():
    output_dir = Path("results/ablations")
    output_dir.mkdir(parents=True, exist_ok=True)

    cfg = load_config()
    n_packets = int(cfg.get("N", 16))
    base_dir = Path(f"data/processed/USTC-TFC2016/binary_N{n_packets}")
    if not base_dir.exists():
        raise FileNotFoundError(f"Locked dataset not found: {base_dir}")

    variant_dir = base_dir / "feature_variants"
    variant_dir.mkdir(parents=True, exist_ok=True)

    k_c = 32
    seeds = [0, 1, 2]
    max_per_class = 5000
    patience = 5
    all_rows = []

    for display_name, variant_name in VARIANTS.items():
        train_variant = materialize_feature_variant(
            base_dir / "train.pkl",
            variant_dir / f"train_{variant_name}.pkl",
            variant_name,
        )
        test_variant = materialize_feature_variant(
            base_dir / "test.pkl",
            variant_dir / f"test_{variant_name}.pkl",
            variant_name,
        )

        print(f"\n{'=' * 60}")
        print(f"Feature variant: {display_name}")
        print(f"{'=' * 60}")

        result = pretrain_and_evaluate(
            train_data_path=str(train_variant),
            test_data_path=str(test_variant),
            output_dir=f"checkpoints/feature_ablation_{variant_name}",
            run_name=f"feature_{variant_name}",
            num_classes=2,
            k_c_list=[k_c],
            seeds=seeds,
            regime=cfg.get("regime", "all"),
            patience=patience,
            max_per_class=max_per_class,
        )

        eval_k = result["eval"][f"k_c={k_c}"]
        for seed_result in eval_k["per_seed"]:
            all_rows.append(
                {
                    "feature_set": display_name,
                    "seed": seed_result["seed"],
                    "accuracy": round(seed_result["accuracy"], 6),
                    "f1_macro": round(seed_result["f1_macro"], 6),
                }
            )

    csv_path = output_dir / "feature_ablation.csv"
    with open(csv_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["feature_set", "seed", "accuracy", "f1_macro"])
        writer.writeheader()
        writer.writerows(all_rows)

    json_path = output_dir / "feature_ablation.json"
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(
            {
                "block": "B8",
                "description": "Feature ablation",
                "k_c": k_c,
                "seeds": seeds,
                "phase_a_config": cfg,
                "results": all_rows,
                "timestamp": datetime.now().isoformat(),
            },
            f,
            indent=2,
        )

    print(f"\n{'=' * 60}")
    print("Feature Ablation Summary")
    print(f"{'=' * 60}")
    for display_name in VARIANTS:
        rows = [row for row in all_rows if row["feature_set"] == display_name]
        accs = [row["accuracy"] for row in rows]
        f1s = [row["f1_macro"] for row in rows]
        print(
            f"{display_name:24s}: acc={np.mean(accs):.4f}+-{np.std(accs):.4f}  "
            f"F1={np.mean(f1s):.4f}+-{np.std(f1s):.4f}"
        )

    print(f"Saved: {csv_path}, {json_path}")
    return all_rows


if __name__ == "__main__":
    run_feature_ablation()
