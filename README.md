# WAE-YOLO: Morphology-Aware Heterogeneous Attention for Fire and Smoke Detection
This repository has moved to https://github.com/CBNU-CV-Lab/WAE-YOLO.
Official implementation of **WAE-YOLO (Wildfire-Aware Efficient YOLO)**.

WAE-YOLO adds three Wildfire-Aware Attention Modules (WAAMs) to YOLOv8n: Flame WAAMs at P3/P4 and a Smoke WAAM at P5.
The Flame WAAM combines intensity, texture, and boundary cues, and fuses small/large strip-attention paths with input-conditioned, location-wise sigmoid gates.
The Smoke WAAM uses asymmetric 1×11/11×1 and 1×21/21×1 strip convolutions with an input-conditioned gate.

## Contents

| Path | Description |
|---|---|
| `wae_yolo/waam.py` | WAAM implementation |
| `patches/ultralytics-8.4.9-waam.patch` | Registers WAAM in Ultralytics 8.4.9 (`nn/modules/__init__.py`, `nn/tasks.py`) and adds `nn/modules/waam.py` |
| `configs/yolov8-waam.yaml` | WAE-YOLO model definition (scale n, 2 classes) |
| `configs/dfire.yaml` | Dataset template for D-Fire |
| `scripts/train.py` | Training with the settings used in the paper |
| `scripts/eval_test.py` | Test-set evaluation (P, R, mAP@50, mAP@50:95, per-class AP) |
| `splits/dfire/{train,val,test}.txt` | D-Fire image lists used in the paper (14,122 / 3,099 / 4,306 images; file names only) |
| `results/*.csv` | Per-seed results reported in the paper |
| `tests/check_equivalence.py` | Bit-exact output check between this release and the original training code (used by the authors) |

## Installation

Tested with Python 3.10, PyTorch 2.5.1 (CUDA 12.1), and Ultralytics 8.4.9.
Use a fresh environment, or uninstall any existing Ultralytics first (`pip uninstall ultralytics`); otherwise an already installed version can be imported instead of the patched one.

```bash
git clone --depth 1 --branch v8.4.9 https://github.com/ultralytics/ultralytics.git third_party/ultralytics-8.4.9
cd third_party/ultralytics-8.4.9
patch -p1 < ../../patches/ultralytics-8.4.9-waam.patch
pip install -e .
cd ../..
```

## Pretrained weights

The WAE-YOLO weights trained on D-Fire with seeds 0–4 (`wae_yolo_s0.pt` … `wae_yolo_s4.pt`, 6.7 MB each) are available on GitHub Releases: **[Download the pretrained weights (v1.0)](https://github.com/chldbwls8643/WAE-YOLO/releases/tag/v1.0)**.
SHA-256 checksums are listed in `SHA256SUMS.txt` in the same release.

## Evaluation

Arrange D-Fire in YOLO format (`images/` and `labels/` per split) following `splits/dfire/`, set `path` in `configs/dfire.yaml`, and run:

```bash
python scripts/eval_test.py --weights "weights/wae_yolo_s*.pt" --data configs/dfire.yaml --out dfire_test.json --device 0
```

Evaluation settings used in the paper: test split, 640 × 640, batch 16, confidence 0.001, NMS IoU 0.7, max 300 detections, FP32.
P and R are taken at the confidence that maximizes the class-averaged F1 score (Ultralytics default).
With `wae_yolo_s0.pt` this reproduces the seed-0 row of `results/dfire_test_per_seed.csv` (mAP@50 77.14, mAP@50:95 45.01).

## Training

```bash
python scripts/train.py --model configs/yolov8-waam.yaml --data configs/dfire.yaml --seed 0 --device 0
```

Settings used in the paper: 200 epochs, batch 16, 640 × 640, SGD (lr0 0.01, lrf 0.01, momentum 0.937, weight decay 5e-4), 3 warm-up epochs, close_mosaic 10, no early stopping, AMP, deterministic, trained from scratch (no pretrained weights).
The checkpoint used for testing is `best.pt`, selected by the Ultralytics fitness (0.1 × mAP@50 + 0.9 × mAP@50:95) on the validation split.
Main results use seeds 0–4.

## Results

D-Fire test set, mean ± SD over seeds 0–4:

| Model | P | R | mAP@50 | mAP@50:95 |
|---|---|---|---|---|
| YOLOv8n | 77.48 ± 0.78 | 69.92 ± 0.33 | 76.56 ± 0.21 | 44.27 ± 0.10 |
| WAE-YOLO | 78.46 ± 0.70 | 70.36 ± 0.45 | 77.32 ± 0.23 | 44.95 ± 0.07 |

Per-seed values for all compared models, the external datasets (FASDD_UAV, Boreal Forest Fire), and background false alarms are in `results/`.

Per-seed ablation results (Tables 9–12, Table A1): `results/ablation/`

## Notes

- `WAAM(record_stats=False)`: the original training code stored batch-mean gate values in eval mode for analysis. This release keeps that behavior behind the `record_stats` flag (off by default). Outputs are bit-identical either way.
- WAAM BatchNorm layers are not folded by `model.fuse()`.
- Boreal Forest Fire results in the paper were evaluated with PyTorch's default cuDNN TF32 setting (`scripts/eval_test.py --allow-tf32`); D-Fire and FASDD_UAV with TF32 disabled (default of the script).
- Datasets are not redistributed here. Please obtain D-Fire, FASDD_UAV, and Boreal Forest Fire from their original sources cited in the paper.

## License

This repository is released under the [GNU Affero General Public License v3.0](LICENSE) (AGPL-3.0), consistent with Ultralytics, on which it is built.

## Citation

If you use this code, please cite:

```
YouJin Choi and Kyung Joo Cheoi. WAE-YOLO: Morphology-Aware Heterogeneous Attention for Fire and Smoke Detection. Manuscript under revision at Fire (MDPI).
```
