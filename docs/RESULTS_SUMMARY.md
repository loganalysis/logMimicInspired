# Results Summary

The following table is reproduced from `outputs/balanced_4dataset_rerun.json`. Values are mean F1 scores over three random seeds, with standard deviations in parentheses.

| Dataset | Best baseline method | Best baseline F1 (std) | Original method F1 (std) | Balanced method F1 (std) | Original gap (pp) | Balanced gap (pp) |
|---|---|---:|---:|---:|---:|---:|
| BGL | LogRobust | 0.8966 (0.0692) | 0.9443 (0.0061) | 0.9120 (0.0266) | +4.77 | +1.54 |
| HDFS | LogAnomaly | 0.5984 (0.0136) | 0.5866 (0.0538) | 0.6178 (0.0406) | -1.18 | +1.94 |
| OpenStack | LogRobust | 0.9479 (0.0383) | 0.9983 (0.0023) | 0.9792 (0.0190) | +5.05 | +3.13 |
| Hadoop | LogRobust | 0.7400 (0.0199) | 0.7290 (0.0343) | 0.7429 (0.0106) | -1.10 | +0.29 |

Interpretation:

- The original arbitration framework exceeds the strongest mean baseline on BGL and OpenStack.
- The balanced version exceeds the strongest mean baseline on all four datasets under the 5-shot, three-seed protocol.
- The Hadoop balanced margin is only +0.29 percentage points and should be reported cautiously.
- The balanced module improves HDFS and Hadoop, but reduces the original method's margin on BGL and OpenStack.
