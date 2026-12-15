# Per-seed ablation results

Per-seed results for the ablation studies in Tables 9–12 of the paper, and the validation summary in Table A1.

| File | Content |
|---|---|
| `table09_attribute_branches_per_seed.csv` | Table 9: flame attribute branches (Base, I, T, B, I+T, I+B, T+B, I+T+B) |
| `table10_gates_per_seed.csv` | Table 10: flame/smoke gates (No gates, Flame gate only, Smoke gate only, Static weighting, Both gates) |
| `table11_placement_per_seed.csv` | Table 11: attention placement (FFF, SSS, SSF, FFS) |
| `table12_smoke_kernels_per_seed.csv` | Table 12: smoke-branch kernel sizes (11, 21, 31, 11+21, 11+31, 21+31, 11+21+31) |
| `tableA1_validation_summary.csv` | Table A1: validation mAP@50, mAP@50:95, and fitness for each variant, mean and SD over 5 seeds |

- All variants were trained with seeds 0–4. No other seeds are included.
- The row marked "ours" is the same set of five WAE-YOLO runs in every table.
- Checkpoint: for each run we use the epoch with the highest validation fitness, where fitness = 0.1 × mAP@50 + 0.9 × mAP@50:95. This is the Ultralytics `best.pt`.
  - `val_*` columns are read from that epoch.
  - `test_*`, `flame_ap50`, and `smoke_ap50` come from evaluating that checkpoint on the D-Fire test set.
- All values are percentages.
- SD is the sample standard deviation (ddof = 1).
- Means and SDs computed from the per-seed files match the paper to two decimal places.
