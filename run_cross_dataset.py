"""
Block B7: cross-dataset evaluation with strict Phase A reuse rules.

This script avoids redundant USTC pretraining:
1. USTC binary reuses the existing main result.
2. USTC 20-class reuses the USTC encoder and only runs linear probing.
3. MCFP binary is newly pretrained on the locked Phase A window config.

Usage:
    python run_cross_dataset.py
"""

from __future__ import annotations

import csv
import json
import pickle
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import torch

from evaluate_fewshot import run_fewshot_eval
from phase_config import load_config
from pretrain_eval import pretrain_and_evaluate
from preprocess import preprocess_dataset, resolve_output_dir


MAIN_RESULTS_PATH = Path("checkpoints/main_ours/ours_main_results.json")
MAIN_CHECKPOINT_PATH = Path("checkpoints/main_ours/ours_main_best.pt")
OUTPUT_DIR = Path("results/cross_dataset")
K_C = 32
SEEDS = [0]
PRETRAIN_EPOCHS = 100
PROBE_EPOCHS = 50
MAX_PER_CLASS = 30000
EMBEDDING_BATCH_SIZE = 1024


def _load_json(path: Path):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def _load_pickle(path: Path):
    with open(path, "rb") as f:
        return pickle.load(f)


def _detect_sample_shape(data_path: Path):
    data = _load_pickle(data_path)
    if not data:
        raise ValueError(f"Empty dataset: {data_path}")
    return tuple(int(v) for v in data[0][0].shape)


def _ensure_locked_dataset(dataset: str, task: str, n_packets: int, stride: int):
    base_dir = resolve_output_dir(dataset, task, n_packets, stride)
    train_path = base_dir / "train.pkl"
    test_path = base_dir / "test.pkl"

    if train_path.exists() and test_path.exists():
        train_shape = _detect_sample_shape(train_path)
        test_shape = _detect_sample_shape(test_path)
        if train_shape[0] == n_packets and test_shape[0] == n_packets:
            return {
                "base_dir": base_dir,
                "train_path": train_path,
                "test_path": test_path,
                "created_now": False,
                "sample_shape": train_shape,
            }
        raise ValueError(
            f"Dataset exists but window length is inconsistent with locked N={n_packets}: "
            f"{train_path} -> {train_shape}, {test_path} -> {test_shape}"
        )

    print(f"[preprocess] Building locked dataset: {dataset}/{task} with N={n_packets}, S={stride}")
    preprocess_dataset(dataset, task, N=n_packets, S=stride)
    if not train_path.exists() or not test_path.exists():
        raise FileNotFoundError(f"Expected locked dataset was not created: {base_dir}")

    sample_shape = _detect_sample_shape(train_path)
    if sample_shape[0] != n_packets:
        raise ValueError(
            f"Locked dataset generation produced wrong shape for {base_dir}: {sample_shape}"
        )
    return {
        "base_dir": base_dir,
        "train_path": train_path,
        "test_path": test_path,
        "created_now": True,
        "sample_shape": sample_shape,
    }


def _summarize_probe_results(results: list[dict]):
    accs = [row["accuracy"] for row in results]
    f1s = [row["f1_macro"] for row in results]
    return {
        "accuracy_mean": float(np.mean(accs)),
        "accuracy_std": float(np.std(accs)),
        "f1_macro_mean": float(np.mean(f1s)),
        "f1_macro_std": float(np.std(f1s)),
        "n_seeds": len(results),
        "per_seed": results,
    }


def _single_seed_summary(result_block: dict, seed: int):
    seed_rows = [row for row in result_block["per_seed"] if int(row["seed"]) == int(seed)]
    if not seed_rows:
        raise ValueError(f"Seed {seed} not found in reused result block.")
    return _summarize_probe_results(seed_rows)


def _format_row(*, dataset: str, source: str, phase_a_config: dict, pretrain_strategy: str,
                pretrain_epochs: int | None, probe_epochs: int, max_per_class: int | None,
                sample_shape: tuple[int, ...], result_summary: dict, notes: str = ""):
    return {
        "dataset": dataset,
        "method": "Ours",
        "k_c": K_C,
        "seeds": SEEDS,
        "source": source,
        "phase_a_config": phase_a_config,
        "pretrain_strategy": pretrain_strategy,
        "pretrain_epochs": pretrain_epochs,
        "probe_epochs": probe_epochs,
        "max_per_class": max_per_class,
        "sample_shape": list(sample_shape),
        "accuracy_mean": round(result_summary["accuracy_mean"], 6),
        "accuracy_std": round(result_summary["accuracy_std"], 6),
        "f1_macro_mean": round(result_summary["f1_macro_mean"], 6),
        "f1_macro_std": round(result_summary["f1_macro_std"], 6),
        "per_seed": result_summary["per_seed"],
        "notes": notes,
    }


def _write_outputs(results: list[dict], dataset_manifest: dict, cfg: dict, device: torch.device):
    csv_rows = []
    for item in results:
        csv_rows.append(
            {
                "dataset": item["dataset"],
                "method": item["method"],
                "source": item["source"],
                "k_c": item["k_c"],
                "accuracy_mean": item["accuracy_mean"],
                "accuracy_std": item["accuracy_std"],
                "f1_macro_mean": item["f1_macro_mean"],
                "f1_macro_std": item["f1_macro_std"],
                "sample_shape": "x".join(str(v) for v in item["sample_shape"]),
            }
        )

    csv_path = OUTPUT_DIR / "all_datasets.csv"
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "dataset",
                "method",
                "source",
                "k_c",
                "accuracy_mean",
                "accuracy_std",
                "f1_macro_mean",
                "f1_macro_std",
                "sample_shape",
            ],
        )
        writer.writeheader()
        writer.writerows(csv_rows)

    json_path = OUTPUT_DIR / "all_datasets.json"
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(
            {
                "block": "B7",
                "description": "Cross-dataset evaluation with locked Phase A reuse",
                "phase_a_config": cfg,
                "k_c": K_C,
                "seeds": SEEDS,
                "pretrain_epochs": PRETRAIN_EPOCHS,
                "probe_epochs": PROBE_EPOCHS,
                "max_per_class_new_pretraining_only": MAX_PER_CLASS,
                "device": str(device),
                "dataset_manifest": dataset_manifest,
                "results": results,
                "timestamp": datetime.now().isoformat(),
            },
            f,
            indent=2,
        )
    return csv_path, json_path


def run_cross_dataset():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    cfg = load_config()
    if not cfg.get("locked", False):
        raise RuntimeError("Phase A config is not locked. Cross-dataset must use the locked config.")

    n_packets = int(cfg["N"])
    stride = int(cfg["S"])
    regime = cfg["regime"]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    if not MAIN_RESULTS_PATH.exists():
        raise FileNotFoundError(f"Missing main result for reuse: {MAIN_RESULTS_PATH}")
    if not MAIN_CHECKPOINT_PATH.exists():
        raise FileNotFoundError(f"Missing main checkpoint for reuse: {MAIN_CHECKPOINT_PATH}")

    results = []
    dataset_manifest = {}
    csv_path = OUTPUT_DIR / "all_datasets.csv"
    json_path = OUTPUT_DIR / "all_datasets.json"

    # 1) USTC binary: fully reuse the existing main result.
    print("[1/3] Reusing USTC binary main result...")
    ustc_binary_dir = resolve_output_dir("USTC-TFC2016", "binary", n_packets, stride)
    ustc_binary_train = ustc_binary_dir / "train.pkl"
    ustc_binary_test = ustc_binary_dir / "test.pkl"
    if not ustc_binary_train.exists() or not ustc_binary_test.exists():
        raise FileNotFoundError(f"Locked USTC binary dataset not found: {ustc_binary_dir}")

    main_results = _load_json(MAIN_RESULTS_PATH)
    reused_binary_summary = _single_seed_summary(main_results["eval"][f"k_c={K_C}"], SEEDS[0])
    ustc_binary_shape = _detect_sample_shape(ustc_binary_train)
    if ustc_binary_shape[0] != n_packets:
        raise ValueError(f"USTC binary locked dataset shape mismatch: {ustc_binary_shape}")

    results.append(
        _format_row(
            dataset="USTC_binary",
            source="reused_existing_result",
            phase_a_config=cfg,
            pretrain_strategy="reused main comparison result and checkpoint metadata",
            pretrain_epochs=main_results.get("pretrain", {}).get("total_epochs"),
            probe_epochs=main_results.get("config", {}).get("probe_epochs", PROBE_EPOCHS),
            max_per_class=main_results.get("config", {}).get("max_per_class"),
            sample_shape=ustc_binary_shape,
            result_summary=reused_binary_summary,
            notes="Metrics copied from checkpoints/main_ours/ours_main_results.json without rerunning pretraining.",
        )
    )
    dataset_manifest["USTC_binary"] = {
        "train_path": str(ustc_binary_train),
        "test_path": str(ustc_binary_test),
        "sample_shape": list(ustc_binary_shape),
        "source": "locked existing dataset",
    }
    csv_path, json_path = _write_outputs(results, dataset_manifest, cfg, device)
    print(f"[1/3] Partial results saved: {csv_path}, {json_path}")

    # 2) USTC 20-class: reuse the encoder and only evaluate with linear probing.
    print("[2/3] Evaluating USTC 20-class with reused encoder...")
    ustc_20 = _ensure_locked_dataset("USTC-TFC2016", "20class", n_packets, stride)
    probe_results = run_fewshot_eval(
        checkpoint_path=str(MAIN_CHECKPOINT_PATH),
        train_data_path=str(ustc_20["train_path"]),
        test_data_path=str(ustc_20["test_path"]),
        k_c=K_C,
        num_classes=20,
        seeds=SEEDS,
        device=device,
        probe_epochs=PROBE_EPOCHS,
        probe_patience=10,
        train_embedding_strategy='support_only',
        test_embedding_cache_path=OUTPUT_DIR / 'cache' / 'ustc_20class_test_embeddings.npz',
        batch_size=EMBEDDING_BATCH_SIZE,
    )
    ustc_20_summary = _summarize_probe_results(probe_results)
    results.append(
        _format_row(
            dataset="USTC_20class",
            source="reused_pretrained_encoder",
            phase_a_config=cfg,
            pretrain_strategy="reused checkpoints/main_ours/ours_main_best.pt encoder; no USTC 20-class pretraining",
            pretrain_epochs=None,
            probe_epochs=PROBE_EPOCHS,
            max_per_class=None,
            sample_shape=ustc_20["sample_shape"],
            result_summary=ustc_20_summary,
            notes=(
                f"USTC 20-class evaluated with the reused USTC binary encoder on strict N={n_packets}, S={stride} "
                f"data at {ustc_20['base_dir']}."
            ),
        )
    )
    dataset_manifest["USTC_20class"] = {
        "train_path": str(ustc_20["train_path"]),
        "test_path": str(ustc_20["test_path"]),
        "sample_shape": list(ustc_20["sample_shape"]),
        "created_now": ustc_20["created_now"],
        "source": "locked existing dataset" if not ustc_20["created_now"] else "newly preprocessed for locked config",
        "test_embedding_cache_path": str(OUTPUT_DIR / 'cache' / 'ustc_20class_test_embeddings.npz'),
    }
    csv_path, json_path = _write_outputs(results, dataset_manifest, cfg, device)
    print(f"[2/3] Partial results saved: {csv_path}, {json_path}")

    # 3) MCFP binary: newly pretrain on locked config, then evaluate.
    print("[3/3] Building/evaluating MCFP binary...")
    mcfp = _ensure_locked_dataset("MCFP", "binary", n_packets, stride)
    train_start = time.perf_counter()
    mcfp_result = pretrain_and_evaluate(
        train_data_path=str(mcfp["train_path"]),
        test_data_path=str(mcfp["test_path"]),
        output_dir="checkpoints/cross_dataset_MCFP_binary",
        run_name="cross_MCFP_binary",
        num_classes=2,
        k_c_list=[K_C],
        seeds=SEEDS,
        regime=regime,
        epochs=PRETRAIN_EPOCHS,
        probe_epochs=PROBE_EPOCHS,
        seed=0,
        max_per_class=MAX_PER_CLASS,
        train_embedding_strategy='support_only',
        test_embedding_cache_path=str(OUTPUT_DIR / 'cache' / 'mcfp_binary_test_embeddings.npz'),
        embedding_batch_size=EMBEDDING_BATCH_SIZE,
    )
    mcfp_elapsed = round(time.perf_counter() - train_start, 3)
    mcfp_summary = mcfp_result["eval"][f"k_c={K_C}"]
    results.append(
        _format_row(
            dataset="MCFP_binary",
            source="newly_pretrained",
            phase_a_config=cfg,
            pretrain_strategy="new contrastive pretraining on locked MCFP binary data",
            pretrain_epochs=PRETRAIN_EPOCHS,
            probe_epochs=PROBE_EPOCHS,
            max_per_class=MAX_PER_CLASS,
            sample_shape=mcfp["sample_shape"],
            result_summary=mcfp_summary,
            notes=(
                f"MCFP pretraining ran on device={mcfp_result['config']['device']} for "
                f"{mcfp_result['pretrain']['elapsed_seconds']}s (wall clock {mcfp_elapsed}s)."
            ),
        )
    )
    dataset_manifest["MCFP_binary"] = {
        "train_path": str(mcfp["train_path"]),
        "test_path": str(mcfp["test_path"]),
        "sample_shape": list(mcfp["sample_shape"]),
        "created_now": mcfp["created_now"],
        "source": "locked existing dataset" if not mcfp["created_now"] else "newly preprocessed for locked config",
        "checkpoint_path": mcfp_result["pretrain"]["checkpoint_path"],
        "pretrain_elapsed_seconds": mcfp_result["pretrain"]["elapsed_seconds"],
        "test_embedding_cache_path": str(OUTPUT_DIR / 'cache' / 'mcfp_binary_test_embeddings.npz'),
    }
    csv_path, json_path = _write_outputs(results, dataset_manifest, cfg, device)

    print(f"\n{'=' * 72}")
    print("Cross-Dataset Summary")
    print(f"{'=' * 72}")
    for item in results:
        print(
            f"{item['dataset']:14s}  source={item['source']:25s}  "
            f"acc={item['accuracy_mean']:.4f}+-{item['accuracy_std']:.4f}  "
            f"F1={item['f1_macro_mean']:.4f}+-{item['f1_macro_std']:.4f}  "
            f"shape={tuple(item['sample_shape'])}"
        )
    print(f"Saved: {csv_path}, {json_path}")
    return results


if __name__ == "__main__":
    run_cross_dataset()
