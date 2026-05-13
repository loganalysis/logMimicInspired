# Data Layout

This repository does not include the complete raw log datasets. Place downloaded raw datasets under the local `datasets/` directory before running full experiments.

Common source: https://github.com/logpai/loghub

## Datasets Used

| Dataset | Sequences used by loader | Class distribution |
|---|---:|---|
| BGL | 474,795 | normal-dominant, about 12.6:1 |
| HDFS | 575,061 | normal-dominant, about 33.2:1 |
| OpenStack | 20,779 | normal-dominant, about 10.3:1 |
| Hadoop | 36,371 | anomaly-dominant, about 1:14.9 |

The sequence counts refer to the windows or units produced by `src/data/loader.py`, not necessarily the number of raw log lines.

## Expected Local Layout

Place raw datasets under a local `datasets/` directory at the repository root:

```text
datasets/
├── BGL/
│   └── BGL.log
├── HDFS/
│   ├── HDFS.log
│   └── preprocessed/
│       └── anomaly_label.csv
├── openstack_normal1.log
├── openstack_normal2.log
├── openstack_abnormal.log
├── abnormal_label.txt
└── application_*/
    └── *.log
```

Notes:

- BGL labels: `-` means normal/non-alert; any other first-column label is treated as anomaly/alert.
- HDFS labels are read from `preprocessed/anomaly_label.csv`.
- OpenStack labels are inferred from separate normal and abnormal files.
- Hadoop labels are inferred from known normal application IDs in `src/data/loader.py`; `abnormal_label.txt` is retained as dataset documentation.

## Sample Files

`data/sample_logs/` contains tiny synthetic files only for illustrating label formats. They are not used for the saved experiment results.
