# baseline: provenance

Ezra trained the baseline (YOLO26n, lr0 0.01, 80 epochs) on a Colab T4 with Ultralytics 8.4.162 and
torch 2.11.0+cu128. The full run directory is on his Google Drive (`MyDrive/cmpe401/`).

Files in this folder come from two sources:

- **Recovered from the notebook outputs** at commit `fe0b017`, where `src/evaluate.py` and `src/plot_curves.py`
  printed these JSONs and displayed the plot:
  - `metrics_val.json`, `metrics_test.json`: printed by `src/evaluate.py baseline --split val|test`
  - `loss_summary.json`: printed by `src/plot_curves.py baseline`
  - `loss_curves.png`: the figure that cell displayed
- **Copied unchanged from the run directory on Google Drive:** `results.csv`, `args.yaml`, `results.png`,
  `confusion_matrix.png`, `confusion_matrix_normalized.png`, `BoxPR_curve.png`, `BoxF1_curve.png`,
  `BoxP_curve.png`, `BoxR_curve.png`, `labels.jpg`, `val_batch0_labels.jpg`, `val_batch0_pred.jpg`.

Check: running `summarize()` from `src/plot_curves.py` on this `results.csv` reproduces `loss_summary.json`
exactly, and the CSV's best epoch (69) and training time (3.84 h) match `metrics_*.json`.

Weights (`best.pt`, `last.pt`) are not committed; see the README.
