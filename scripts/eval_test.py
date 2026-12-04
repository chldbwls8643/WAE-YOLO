"""Evaluate trained weights on a test split and write a JSON of P, R, mAP@50, mAP@50:95 and per-class results.

Example:
  python scripts/eval_test.py --weights "runs/wae_yolo/yolov8-waam_s*/weights/best.pt" --data configs/dfire.yaml --out dfire_test.json
  python scripts/eval_test.py --weights "weights/wae_yolo_s*.pt" --data configs/dfire.yaml --out dfire_test.json   # released weights
Settings used in the paper: split test, imgsz 640, batch 16, conf 0.001, NMS IoU 0.7, max_det 300, FP32.
P and R are taken at the confidence that maximizes the class-averaged F1 (Ultralytics default).
Per-class results are keyed by the classes present in the split (works for single-class test sets such as Boreal smoke-only).
Note: the paper's D-Fire and FASDD_UAV results were computed with TF32 disabled (default here);
the Boreal results were computed with PyTorch's default cuDNN TF32 setting (--allow-tf32), which changes values by <= 0.03 pp.
"""
import os
os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
import argparse, glob, json
import torch

ap = argparse.ArgumentParser()
ap.add_argument("--weights", nargs="+", required=True)
ap.add_argument("--data", required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--device", default="0")
ap.add_argument("--allow-tf32", action="store_true")
a = ap.parse_args()
torch.backends.cudnn.benchmark = False
torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = a.allow_tf32
from ultralytics import YOLO

res = {}
for w in sorted(p for pat in a.weights for p in glob.glob(pat)):
    # runs/<name>/weights/best.pt -> <name>; any other file (e.g. wae_yolo_s0.pt from the Releases page) -> file stem
    name = os.path.basename(os.path.dirname(os.path.dirname(w))) if os.path.basename(w) == "best.pt" else os.path.splitext(os.path.basename(w))[0]
    v = YOLO(w).val(data=a.data, split="test", imgsz=640, batch=16, device=a.device, workers=8, conf=0.001, iou=0.7, max_det=300,
                    half=False, plots=False, project="runs/test_eval", name=name, exist_ok=True, verbose=False)
    res[name] = {"P": float(v.box.mp), "R": float(v.box.mr), "mAP50": float(v.box.map50), "mAP50-95": float(v.box.map),
                 "per_class": {v.names[int(c)]: [float(x) for x in v.box.class_result(j)] for j, c in enumerate(v.box.ap_class_index)}}
    print(f"{name}  mAP50={res[name]['mAP50']:.4f}  mAP50-95={res[name]['mAP50-95']:.4f}", flush=True)
json.dump(res, open(a.out, "w"), indent=2)
print("wrote", a.out)
