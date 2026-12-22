# Notebook reference data: cycle integrity

Notebook results for Cell 5 (cycle integrity), produced by the notebook's own code (`ratatosk-claude/src`,
version `1.9.0.75`, the source `Ratatosk 1.9.0.75 inline.ipynb` is built from) on the histogram path, for both test
files:

| Folder   | File                                             | Theoretical capacity |
| -------- | ------------------------------------------------ | -------------------- |
| `mnc111` | `JQ_MNC111_3-4.5V_0.1C_B_08052026.xlsx`          | 278 mAh/g            |
| `p3`     | `JQ-P3-NaNiMnO2-35_-2-4.2V-0.1C-A-20062025.xlsx` | 160 mAh/g            |

The package must reproduce these, numbers to within 1e-9 because the sums behind them round differently from one CPU
to another, and everything else exactly. Both `integrity_report.csv` files are byte-identical to the
`_cycle_integrity.csv` written by a full headless run of the notebook.

| File                     | Contents                                                                                   |
| ------------------------ | ------------------------------------------------------------------------------------------ |
| `integrity_report.csv`   | `analyse.integrity_report`, written as the notebook writes it (`to_csv(index=False)`)      |
| `termination_check.csv`  | `analyse.termination_check`                                                                |
| `early_terminations.csv` | `analyse.early_terminations`                                                               |
| `integrity.json`         | `last_useful_cycle`, `half_cycles_in_progress` and `cell_integrity_verdict` with reasons   |

They were generated with the script in `../preprocess/README.md`, which writes everything except the cell verdict, and
`cell_integrity_verdict` applied to the resulting `integrity_report.csv`.
