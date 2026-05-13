# Few-Shot Log Anomaly Detection Code and Results

This repository contains key code, result files, generated figures, tests, and dataset layout notes for few-shot log anomaly detection experiments.

## What Is Included

- `src/`: detector implementations, arbitration logic, data loaders, metrics, and configuration.
- `scripts/`: main experiment and figure-generation scripts.
- `tests/`: regression tests for label parsing, balanced loss, arbitration, and detector behavior.
- `outputs/balanced_4dataset_rerun.json`: saved experiment result file.
- `outputs/figures/`: result figures generated from the saved result file, plus the manually drawn framework figure.
- `data/`: dataset manifest, sample log files, and local data layout notes.
- `docs/`: result summary.

Full raw log datasets are not included. The `data/README.md` file documents the expected local directory layout.

## Main Result Source

Tables and figures can be reproduced from:

```text
outputs/balanced_4dataset_rerun.json
```

The reported protocol is:

- k-shot: 5
- random seeds: 42, 123, 456
- balanced test size: 200
- metric: F1 score
- datasets: BGL, HDFS, OpenStack, Hadoop

## Key Results

These are mean F1 scores over three random seeds. The standard deviations reported in the paper are also available in `outputs/balanced_4dataset_rerun.json`.

| Dataset | Best baseline method | Best baseline F1 (std) | Original method F1 (std) | Balanced method F1 (std) | Original gap (pp) | Balanced gap (pp) |
|---|---|---:|---:|---:|---:|---:|
| BGL | LogRobust | 0.8966 (0.0692) | 0.9443 (0.0061) | 0.9120 (0.0266) | +4.77 | +1.54 |
| HDFS | LogAnomaly | 0.5984 (0.0136) | 0.5866 (0.0538) | 0.6178 (0.0406) | -1.18 | +1.94 |
| OpenStack | LogRobust | 0.9479 (0.0383) | 0.9983 (0.0023) | 0.9792 (0.0190) | +5.05 | +3.13 |
| Hadoop | LogRobust | 0.7400 (0.0199) | 0.7290 (0.0343) | 0.7429 (0.0106) | -1.10 | +0.29 |

The Hadoop balanced margin is small and should be interpreted cautiously.

## Installation

Python 3.10 or later is recommended.

```bash
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

## Quick Verification

Run the regression tests:

```bash
python -m pytest tests -p no:cacheprovider -q
```

Generate result figures from the saved result file:

```bash
python scripts/generate_figures.py
```

The conceptual framework figure is maintained as `outputs/figures/figure_framework.png` and is not overwritten by the generation script.

## Reproducing Full Experiments

After downloading and placing the public datasets according to `data/README.md`, run:

```bash
python scripts/run_balanced_4datasets.py --output outputs/balanced_4dataset_rerun.json
```

The full experiment trains multiple small neural models across four datasets and three random seeds, so runtime depends on hardware and dataset I/O speed.

## Repository Layout

```text
.
├── data/
│   ├── README.md
│   ├── dataset_manifest.json
│   └── sample_logs/
├── docs/
│   └── RESULTS_SUMMARY.md
├── outputs/
│   ├── balanced_4dataset_rerun.json
│   └── figures/
├── scripts/
├── src/
├── tests/
├── LICENSE
├── README.md
└── requirements.txt
```

## License

Code is released under the MIT License. Public datasets remain under the terms of their original providers.
