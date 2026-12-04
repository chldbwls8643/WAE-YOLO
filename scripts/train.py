"""Train WAE-YOLO (or YOLOv8n) on D-Fire with the settings used in the paper (one seed per run).

Example:
  python scripts/train.py --model configs/yolov8-waam.yaml --data configs/dfire.yaml --seed 0 --device 0
Settings: 200 epochs, batch 16, imgsz 640, SGD (lr0 0.01, lrf 0.01, momentum 0.937, weight decay 5e-4), warm-up 3 epochs,
close_mosaic 10, patience 0 (no early stopping), AMP, deterministic, trained from scratch (no pretrained weights).
"""
import os
os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
import argparse
import torch
torch.backends.cudnn.benchmark = False
torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False
from ultralytics import YOLO


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True, help="model yaml, e.g. configs/yolov8-waam.yaml or yolov8n.yaml")
    p.add_argument("--data", required=True, help="dataset yaml, e.g. configs/dfire.yaml")
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--device", default="0")
    p.add_argument("--project", default="runs/wae_yolo")
    p.add_argument("--name", default=None)
    p.add_argument("--epochs", type=int, default=200)
    p.add_argument("--batch", type=int, default=16)
    p.add_argument("--imgsz", type=int, default=640)
    p.add_argument("--workers", type=int, default=8)
    a = p.parse_args()
    YOLO(a.model).train(
        data=a.data, epochs=a.epochs, batch=a.batch, imgsz=a.imgsz, device=a.device, workers=a.workers, seed=a.seed, deterministic=True,
        optimizer="SGD", lr0=0.01, lrf=0.01, momentum=0.937, weight_decay=0.0005, warmup_epochs=3.0, warmup_momentum=0.8, warmup_bias_lr=0.1,
        close_mosaic=10, patience=0, amp=True, pretrained=False, val=True, plots=False, save_period=-1,
        project=a.project, name=a.name or f"{os.path.splitext(os.path.basename(a.model))[0]}_s{a.seed}", exist_ok=False)


if __name__ == "__main__":
    main()
