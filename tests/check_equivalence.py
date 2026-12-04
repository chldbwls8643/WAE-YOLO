"""Check that the release WAAM (record_stats off by default) gives bit-identical outputs to the original training code.

Step 1 (original code on PYTHONPATH):   python tests/check_equivalence.py ref  --weights best.pt --images img1.jpg ... --out ref.pt
Step 2 (patched Ultralytics 8.4.9):     python tests/check_equivalence.py test --weights best.pt --cfg configs/yolov8-waam.yaml --ref ref.pt
Runs on CPU in FP32. Inputs: 3 random tensors (seed 0) + the given images letterboxed to 640x640.
Compared: raw eval-mode outputs of the unfused and fused model (torch.equal, bitwise).
"""
import argparse, copy, os
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
import numpy as np
import torch
from PIL import Image

torch.backends.cudnn.allow_tf32 = False
torch.use_deterministic_algorithms(True)


def inputs(images):
    g = torch.Generator().manual_seed(0)
    xs = [torch.rand(1, 3, 640, 640, generator=g) for _ in range(3)]
    for p in images:
        im = Image.open(p).convert("RGB"); s = 640 / max(im.size)
        im = im.resize((round(im.width * s), round(im.height * s)))
        canvas = Image.new("RGB", (640, 640), (114, 114, 114)); canvas.paste(im, ((640 - im.width) // 2, (640 - im.height) // 2))
        xs.append(torch.from_numpy(np.asarray(canvas).copy()).permute(2, 0, 1)[None].float() / 255)
    return xs


def run(model, xs):
    out = []
    with torch.no_grad():
        for x in xs:
            y = model(x)
            out.append(y[0] if isinstance(y, (list, tuple)) else y)
    return out


def stats(model):
    keys = ("last_gate_mean", "last_gate_std", "last_fusion", "last_smoke_gate", "last_smoke_gate_std")
    return {f"{i}.{k}": getattr(m, k).clone() for i, m in enumerate(model.model) if type(m).__name__ == "WAAM" for k in keys if hasattr(m, k)}


ap = argparse.ArgumentParser()
ap.add_argument("mode", choices=["ref", "test"]); ap.add_argument("--weights", required=True)
ap.add_argument("--images", nargs="*", default=[]); ap.add_argument("--out"); ap.add_argument("--ref"); ap.add_argument("--cfg")
a = ap.parse_args()
from ultralytics import YOLO
import ultralytics
print("ultralytics", ultralytics.__version__, ultralytics.__file__)
if a.mode == "ref":
    m = YOLO(a.weights).model.float().eval()
    xs = inputs(a.images)
    unf = run(m, xs); st = stats(m)
    fused = run(copy.deepcopy(m).fuse(), xs)
    torch.save(dict(xs=xs, unfused=unf, fused=fused, stats=st), a.out)
    print("saved", a.out, len(xs), "inputs,", len(st), "stat tensors")
else:
    from ultralytics.nn.tasks import DetectionModel
    R = torch.load(a.ref)
    xs = R["xs"]
    same = lambda A, B: all(torch.equal(p, q) for p, q in zip(A, B)) and len(A) == len(B)
    ok = {}
    # (1) weights file loaded directly (pickled modules now use the release WAAM class; record_stats attribute absent -> off)
    m1 = YOLO(a.weights).model.float().eval()
    before = stats(m1)  # checkpoints pickled during training may already carry last_* attributes from validation
    ok["load best.pt: unfused"] = same(run(m1, xs), R["unfused"])
    after = stats(m1)
    ok["load best.pt: fused"] = same(run(copy.deepcopy(m1).fuse(), xs), R["fused"])
    ok["load best.pt: forward does not update stats (record_stats off)"] = before.keys() == after.keys() and all(torch.equal(before[k], after[k]) for k in before)
    print(f"  (stat attributes already in checkpoint: {len(before)}; differ from reference stats of last input: "
          f"{any(not torch.equal(before[k], R['stats'][k]) for k in before if k in R['stats'])})")
    # (2) fresh model from the release yaml + state_dict (record_stats=False default)
    m2 = DetectionModel(a.cfg, nc=2, verbose=False).float()
    m2.load_state_dict(m1.state_dict()); m2.eval()
    ok["yaml + state_dict: unfused"] = same(run(m2, xs), R["unfused"])
    ok["yaml + state_dict: fused"] = same(run(copy.deepcopy(m2).fuse(), xs), R["fused"])
    # (3) record_stats=True: same outputs and the same stored statistics as the original code (last input)
    for mm in m2.model:
        if type(mm).__name__ == "WAAM":
            mm.record_stats = True
    ok["record_stats=True: unfused"] = same(run(m2, xs), R["unfused"])
    s2 = stats(m2)
    ok["record_stats=True: statistics equal original"] = s2.keys() == R["stats"].keys() and all(torch.equal(s2[k], R["stats"][k]) for k in s2)
    for k, v in ok.items():
        print(("PASS " if v else "FAIL ") + k)
    print("ALL PASS" if all(ok.values()) else "SOME FAILED")
