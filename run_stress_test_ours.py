"""
Packet-loss stress test for the proposed method.

Evaluates the pre-trained encoder (frozen, linear-probe adaptation) on test
channel units whose packets are dropped at random. For a loss rate r,
round(r * n_obs) observed packets are removed uniformly without replacement;
both their features and their observed-mask entries are set to zero. At least
one observed packet is kept in every channel unit.

Usage:
    python run_stress_test_ours.py                          # 0/5/10/20/30 % loss, K_c=32, seeds 0-4
    python run_stress_test_ours.py --seeds 0 --loss-rates 0.0 0.3
"""

from __future__ import annotations

import argparse
import csv
import json
import pickle
from datetime import datetime
from pathlib import Path

import numpy as np
import torch

from evaluate_fewshot import sample_few_shot, train_linear_probe
from experiment_utils import corrupt_masked_sequence
from model import ContrastiveModel
from phase_config import load_config


DEFAULT_LOSS_RATES = [0.0, 0.05, 0.10, 0.20, 0.30]


def _load_pickle(path):
    with open(path, 'rb') as f:
        return pickle.load(f)


def _extract_masked_embeddings(encoder, data, device, batch_size=512):
    samples = np.array([item[0] for item in data], dtype=np.float32)
    labels = np.array([item[1] for item in data], dtype=np.int64)
    encoder.eval()
    embs = []
    with torch.no_grad():
        for i in range(0, len(samples), batch_size):
            batch = torch.from_numpy(samples[i:i + batch_size]).float().to(device)
            embs.append(encoder(batch).cpu().numpy())
    return np.concatenate(embs, axis=0), labels


def _build_corrupted(data, loss_rate):
    rng = np.random.RandomState(int(loss_rate * 1000) + 7)
    return [(corrupt_masked_sequence(x, loss_rate, rng), y) for x, y in data]


def _evaluate_with_probe(train_embs, train_labels, test_embs, test_labels, num_classes, d_model, device, k_c, seeds):
    rows = []
    for seed in seeds:
        fs_idx = sample_few_shot(train_labels, k_c, seed)
        metrics = train_linear_probe(
            train_embs[fs_idx],
            train_labels[fs_idx],
            test_embs,
            test_labels,
            num_classes=num_classes,
            d_model=d_model,
            device=device,
        )
        rows.append({"seed": seed, "accuracy": metrics["accuracy"], "f1_macro": metrics["f1_macro"]})
    return rows


def run_stress_test(args):
    cfg = load_config()
    n_packets = int(cfg.get("N", 16))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    data_dir = Path(args.data_dir) if args.data_dir else Path(f"data/processed/USTC-TFC2016/binary_N{n_packets}")
    train_path = data_dir / "train.pkl"
    test_path = data_dir / "test.pkl"
    ckpt_path = Path(args.checkpoint)
    for path in (ckpt_path, train_path, test_path):
        if not path.exists():
            raise FileNotFoundError(
                f"{path} not found. Build the data with `python preprocess.py --dataset USTC-TFC2016 "
                f"--task binary --N {n_packets} --S {cfg.get('S', n_packets // 2)}` and the checkpoint "
                f"with `python run_ours.py`."
            )

    print(f"Checkpoint: {ckpt_path}")
    print(f"Data: {data_dir}")
    print(f"Device: {device}, K_c={args.k_c}, seeds={args.seeds}, loss rates={args.loss_rates}")

    model = ContrastiveModel(d_model=128, nhead=4, num_layers=4, proj_dim=64).to(device)
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    model.load_state_dict(ckpt["model_state_dict"])
    encoder = model.encoder

    train_data = _load_pickle(train_path)
    test_data = _load_pickle(test_path)
    train_embs, train_labels = _extract_masked_embeddings(encoder, train_data, device)
    d_model = train_embs.shape[1]
    num_classes = int(len(np.unique(train_labels)))

    all_rows = []
    for loss_rate in args.loss_rates:
        corrupted = _build_corrupted(test_data, loss_rate)
        test_embs, test_labels = _extract_masked_embeddings(encoder, corrupted, device)
        probe_rows = _evaluate_with_probe(
            train_embs,
            train_labels,
            test_embs,
            test_labels,
            num_classes=num_classes,
            d_model=d_model,
            device=device,
            k_c=args.k_c,
            seeds=args.seeds,
        )
        for row in probe_rows:
            all_rows.append(
                {
                    "method": "Ours",
                    "loss_rate": loss_rate,
                    "seed": row["seed"],
                    "accuracy": round(row["accuracy"], 6),
                    "f1_macro": round(row["f1_macro"], 6),
                }
            )
        accs = [row["accuracy"] for row in probe_rows]
        print(f"loss={loss_rate:>5}: accuracy={np.mean(accs):.4f}+-{np.std(accs):.4f}")

    summary = {}
    for loss_rate in args.loss_rates:
        rows = [row for row in all_rows if row["loss_rate"] == loss_rate]
        if rows:
            summary[str(loss_rate)] = {
                "accuracy_mean": float(np.mean([row["accuracy"] for row in rows])),
                "accuracy_std": float(np.std([row["accuracy"] for row in rows])),
                "f1_macro_mean": float(np.mean([row["f1_macro"] for row in rows])),
                "f1_macro_std": float(np.std([row["f1_macro"] for row in rows])),
            }

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    csv_path = output_dir / "packet_loss_ours.csv"
    with open(csv_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["method", "loss_rate", "seed", "accuracy", "f1_macro"])
        writer.writeheader()
        writer.writerows(all_rows)

    json_path = output_dir / "packet_loss_ours.json"
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(
            {
                "description": "Packet-loss stress test (Ours)",
                "phase_a_config": cfg,
                "checkpoint": str(ckpt_path),
                "k_c": args.k_c,
                "seeds": args.seeds,
                "loss_rates": args.loss_rates,
                "results": all_rows,
                "summary": summary,
                "timestamp": datetime.now().isoformat(),
            },
            f,
            indent=2,
        )

    print(f"\n{'=' * 60}")
    print("Packet-Loss Stress Test Summary (Ours)")
    print(f"{'=' * 60}")
    for loss_rate in args.loss_rates:
        values = summary.get(str(loss_rate))
        if values:
            print(f"{int(float(loss_rate) * 100):>3d}%: accuracy={values['accuracy_mean']:.4f}"
                  f"+-{values['accuracy_std']:.4f}  F1-macro={values['f1_macro_mean']:.4f}")
    print(f"Saved: {csv_path}, {json_path}")
    return all_rows


def parse_args():
    parser = argparse.ArgumentParser(description="Packet-loss stress test (Ours)")
    parser.add_argument("--checkpoint", default="checkpoints/main_ours/ours_main_best.pt")
    parser.add_argument("--data-dir", default=None,
                        help="Directory with train.pkl / test.pkl (default: derived from the locked config)")
    parser.add_argument("--k-c", dest="k_c", type=int, default=32, help="Labeled samples per class")
    parser.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2, 3, 4])
    parser.add_argument("--loss-rates", nargs="+", type=float, default=DEFAULT_LOSS_RATES)
    parser.add_argument("--output-dir", default="results/stress_test")
    return parser.parse_args()


if __name__ == "__main__":
    run_stress_test(parse_args())
