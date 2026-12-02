# Label-Efficient Contrastive Learning Based on Stochastic Packet Masking for Encrypted Malicious Traffic Detection

[![BlockSys 2026](https://img.shields.io/badge/BlockSys%202026-Springer%20CCIS-004085)](https://blocksys.info/2026/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

<!-- TODO: add the DOI / Springer link of the published version once available. -->

Official implementation of the method proposed in the paper accepted at **BlockSys 2026** (The 8th
International Conference on Blockchain, Artificial Intelligence, and Trustworthy Systems, July 29–31,
2026, Chengdu, China), to be published by Springer in the *Communications in Computer and Information
Science* (CCIS) series.

**Authors:** Yanze Qu, Chaofan Zheng, Minxi Liao, Hailong Ma, Yiming Jiang, Wenbo Wang —
Information Engineering University, Zhengzhou, China.

## Overview

Encrypted malicious traffic detection is hard to deploy in practice: labels are scarce, and packet
observations are incomplete whenever the network drops packets. This repository implements a
label-efficient contrastive learning pipeline that addresses both problems. A Transformer encoder is
pre-trained on **unlabeled** traffic with **SPM (Stochastic Packet Masking)** — an augmentation that
mimics packet loss under three regimes (normal, congested, adversarial) — over a metadata-only
**channel-unit** representation. The frozen encoder is then adapted to detection with a lightweight
linear probe trained on only $K_c$ labeled samples per class.

## Method

- **Channel units.** Packets are grouped by unordered IP pairs instead of 5-tuples, so one unit
  covers the whole bidirectional interaction between two endpoints. Each channel is cut into windows
  of $N=16$ packets with stride $S=8$. Every packet is a 6-D metadata vector
  `[direction, length, relative timestamp, protocol, TCP flags, observed-mask]` — no payload and no
  endpoint addresses.
- **Stochastic Packet Masking (SPM).** For each sample a loss regime is drawn uniformly at random and
  fixes the masking rate and burst length. Non-overlapping bursts of packets are masked, always
  leaving at least one packet visible. Two independently masked views form a positive pair.

  | Regime | Masking rate | Burst length |
  |---|---|---|
  | normal | $U(0.02,\,0.10)$ | {1, 2} |
  | congested | $U(0.10,\,0.20)$ | {2, 3} |
  | adversarial | $U(0.20,\,0.30)$ | {3, 5} |

- **Encoder and objective.** A 4-layer Transformer ($d_{\text{model}}=128$, 4 heads) consumes the five
  packet features and uses the observed-mask only for attention masking and mean pooling. An MLP
  projection head (64-D) feeds the InfoNCE loss ($\tau=0.07$). The encoder has about 0.3M parameters.
- **Few-shot adaptation.** The encoder is frozen; a linear probe is trained on the $K_c$ labeled
  samples per class (Adam, up to 50 epochs, early stopping).

## Results

Results reported in the paper on the USTC-TFC2016 binary task. Comparisons with supervised,
pre-training, semi-supervised and contrastive baselines are reported in the paper.

**Few-shot accuracy (%) by label budget**

| $K_c$ (labeled samples per class) | 4 | 8 | 16 | 32 | 64 |
|---|---|---|---|---|---|
| Accuracy | 70.84 | 81.84 | 91.12 | **94.17** | 95.63 |

At $K_c=32$: 94.17 ± 1.04 accuracy and 94.06 ± 1.05 macro-F1 (mean ± std).

**Packet-loss stress test** (accuracy, %, test-time packets dropped at random)

| 0% | 5% | 10% | 20% | 30% | Δ (30% − 0%) |
|---|---|---|---|---|---|
| 94.17 | 94.35 | 94.43 | 94.11 | 93.58 | **−0.59** |

**2×2 factorial ablation** (representation × augmentation, $K_c=32$)

| Representation | Augmentation | Accuracy (%) | Macro-F1 (%) |
|---|---|---|---|
| 5-tuple | Delay | 80.20 ± 2.44 | 79.32 ± 2.72 |
| 5-tuple | SPM | 90.30 ± 1.46 | 90.12 ± 1.44 |
| Channel unit | Delay | 92.81 ± 0.94 | 92.70 ± 0.94 |
| Channel unit | SPM | **94.17 ± 1.04** | **94.06 ± 1.05** |

**Loss-regime ablation** ($K_c=32$)

| Regime | Accuracy (%) | Macro-F1 (%) |
|---|---|---|
| normal | 89.67 ± 2.16 | 88.46 ± 2.32 |
| congested | 88.20 ± 2.93 | 86.94 ± 3.11 |
| adversarial | 91.88 ± 3.97 | 90.84 ± 4.22 |
| all (uniform mix) | **94.17 ± 1.04** | **94.06 ± 1.05** |

Accuracy at $K_c=32$ on the additional datasets in the paper: Aposemat IoT-23 **96.27 ± 0.87**,
MCFP (self-built) **91.25 ± 1.34**.

## Repository structure

```
.
├── config/
│   └── phase_a_locked.json          # locked window configuration: N=16, S=8, regime="all"
│
├── preprocess.py                    # PCAP → channel units (feature engineering)
├── spm.py                           # Stochastic Packet Masking
├── model.py                         # masked-attention Transformer encoder, projection head, InfoNCE
├── train_contrastive.py             # contrastive pre-training loop
├── evaluate_fewshot.py              # embedding extraction and linear-probe evaluation
├── pretrain_eval.py                 # shared pre-train → few-shot evaluation pipeline
├── phase_config.py                  # reads config/phase_a_locked.json
├── experiment_utils.py              # packet-loss corruption and feature-variant helpers
│
├── run_ours.py                      # main experiment: SPM pre-training + few-shot evaluation
├── run_stress_test_ours.py          # packet-loss stress test (0–30 %)
├── run_sanity.py                    # sanity check: the model overfits 100 samples
├── run_factorial.py                 # 2×2 factorial: {5-tuple, channel unit} × {delay, SPM}
├── run_ablation_window_fast.py      # window-size ablation, N ∈ {8, 16, 32, 64, 128}
├── run_ablation_regime.py           # loss-regime ablation
├── run_feature_ablation.py          # feature-subset ablation
└── run_cross_dataset.py             # USTC 20-class and MCFP evaluation
```

## Getting started

### Environment

- Python 3.10+ (tested with 3.12.0), PyTorch 2.3.0, CUDA 11.8, one NVIDIA GPU
- Other dependencies: numpy, scikit-learn, scipy, scapy, tqdm

```bash
conda create -n spm python=3.12 -y
conda activate spm
pip install torch numpy scikit-learn scipy scapy tqdm
```

### Data preparation

1. Download **USTC-TFC2016** (10 malware classes and 10 benign classes), e.g. from the
   [dataset page](https://github.com/yungshenglu/USTC-TFC2016). Edit `DATASET_PATHS` at the top of
   `preprocess.py` to point to your local copy.
2. Build channel units with the locked window ($N=16$, stride 8):

   ```bash
   python preprocess.py --dataset USTC-TFC2016 --task binary --N 16 --S 8
   ```

   This writes `data/processed/USTC-TFC2016/binary_N16/{train,test}.pkl`. Channels are split into
   train/test **before** windowing, so windows from one channel never end up in both partitions.

## Usage

Run every command from the repository root. Checkpoints are written to `checkpoints/`
(`checkpoints/main_ours/ours_main_best.pt` after step 2) and metrics to `results/` (CSV and JSON).

```bash
# 1) Sanity check: the model can overfit 100 samples (uses the default window in binary/, i.e. N=32)
python run_sanity.py

# 2) Main experiment: SPM contrastive pre-training + few-shot linear probing,
#    K_c ∈ {4, 8, 16, 32, 64}, seeds 0-4
python run_ours.py

# 3) Packet-loss stress test at 0 / 5 / 10 / 20 / 30 % (uses the checkpoint from step 2)
python run_stress_test_ours.py

# 4) Ablations
python run_factorial.py                 # needs train_5tuple.pkl / test_5tuple.pkl next to train.pkl
python run_ablation_window_fast.py      # needs preprocessed data for every N (stride N/2)
python run_ablation_regime.py           # uses the default window in binary/ (N=32)
python run_feature_ablation.py

# 5) Cross-dataset evaluation (USTC 20-class, MCFP)
python run_cross_dataset.py
```

`run_ours.py` and `run_stress_test_ours.py` accept `--k_c`/`--k-c`, `--seeds`, `--epochs` and output
directory options for quick runs; see `--help`.

## Scope of this release

This repository contains the implementation of the proposed method only: channel-unit preprocessing,
SPM, contrastive pre-training, few-shot linear-probe evaluation, the packet-loss stress test and the
ablation studies. Baseline implementations, plotting scripts, datasets, model checkpoints and result
files are not included.

## Citation

If you find this work useful, please cite:

```bibtex
@inproceedings{qu2026spm,
  title     = {Label-Efficient Contrastive Learning Based on Stochastic Packet Masking
               for Encrypted Malicious Traffic Detection},
  author    = {Qu, Yanze and Zheng, Chaofan and Liao, Minxi and Ma, Hailong and Jiang, Yiming and Wang, Wenbo},
  booktitle = {The 8th International Conference on Blockchain, Artificial Intelligence,
               and Trustworthy Systems (BlockSys 2026)},
  address   = {Chengdu, China},
  month     = jul,
  year      = {2026},
  publisher = {Springer},
  series    = {Communications in Computer and Information Science},
  note      = {To appear}  % TODO: replace with volume, pages and DOI
}
```

## License

The code in this repository is released under the [MIT License](LICENSE).

## Acknowledgements

The channel-unit representation follows Qu et al., *A malware traffic detection method based on
Victim-Attacker interaction patterns* (Computers & Security, 2025). The primary benchmark is
[USTC-TFC2016](https://github.com/yungshenglu/USTC-TFC2016) (Wang et al., ICISSP 2017).
