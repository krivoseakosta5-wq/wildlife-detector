from pathlib import Path
import yaml
import numpy as np
from ultralytics import YOLO

model = YOLO("yolo26n.pt")   # COCO, 80 класів, БЕЗ донавчання
data = yaml.safe_load(Path("dataset_merged/data.yaml").read_text(encoding="utf-8"))
names = data["names"]
nc = data["nc"]

COCO_TO_OURS = {
    "bear": "Bear", "cat": "Cat", "cow": "Cow",
    "dog": "Dog", "elephant": "Elephant", "bird": "Bird",
}

valid_images = Path("dataset_merged/valid/images")
valid_labels = Path("dataset_merged/valid/labels")

# GT
gts = []
for img_path in sorted(valid_images.glob("*")):
    lbl_path = valid_labels / (img_path.stem + ".txt")
    if not lbl_path.exists():
        continue
    for line in lbl_path.read_text(encoding="utf-8").splitlines():
        parts = line.strip().split()
        if len(parts) < 5:
            continue
        cls = int(parts[0])
        x, y, w, h = map(float, parts[1:5])
        x1, y1 = x - w/2, y - h/2
        x2, y2 = x + w/2, y + h/2
        gts.append((img_path.stem, cls, (x1, y1, x2, y2)))

# Preds
preds = []
for img_path in sorted(valid_images.glob("*")):
    results = model.predict(str(img_path), conf=0.001, device=0, verbose=False)
    for r in results:
        img_h, img_w = r.orig_shape
        for box in r.boxes:
            coco_name = model.names[int(box.cls)]
            our_name = COCO_TO_OURS.get(coco_name)
            if our_name is None:
                continue
            our_idx = names.index(our_name)
            x1, y1, x2, y2 = box.xyxy[0].tolist()
            preds.append((img_path.stem, our_idx, float(box.conf),
                          (x1/img_w, y1/img_h, x2/img_w, y2/img_h)))

def iou(b1, b2):
    x1, y1 = max(b1[0], b2[0]), max(b1[1], b2[1])
    x2, y2 = min(b1[2], b2[2]), min(b1[3], b2[3])
    inter = max(0, x2 - x1) * max(0, y2 - y1)
    a1 = (b1[2]-b1[0])*(b1[3]-b1[1])
    a2 = (b2[2]-b2[0])*(b2[3]-b2[1])
    return inter / (a1 + a2 - inter + 1e-9)

def compute_ap(preds_cls, gts_cls, iou_thr):
    if not gts_cls:
        return 0.0
    gt_by_img = {}
    for img_id, box in gts_cls:
        gt_by_img.setdefault(img_id, []).append(box)
    matched = {k: [False]*len(v) for k, v in gt_by_img.items()}
    tp, fp = [], []
    for img_id, conf, box in sorted(preds_cls, key=lambda x: -x[1]):
        gt_boxes = gt_by_img.get(img_id, [])
        best_iou, best_j = 0, -1
        for j, gt_box in enumerate(gt_boxes):
            if matched[img_id][j]:
                continue
            v = iou(box, gt_box)
            if v > best_iou:
                best_iou, best_j = v, j
        if best_iou >= iou_thr and best_j >= 0:
            tp.append(1); fp.append(0); matched[img_id][best_j] = True
        else:
            tp.append(0); fp.append(1)
    if not tp:
        return 0.0
    tp_c = np.cumsum(tp); fp_c = np.cumsum(fp)
    rec = tp_c / (len(gts_cls) + 1e-9)
    pre = tp_c / (tp_c + fp_c + 1e-9)
    ap = 0.0
    for i in range(len(rec)):
        ap += pre[i] * (rec[i] - (rec[i-1] if i > 0 else 0))
    return ap

ious = [0.5 + 0.05*i for i in range(10)]
aps = {}
for t in ious:
    s = 0.0
    for cls in range(nc):
        pc = [(i, c, b) for i, cc, c, b in preds if cc == cls]
        gc = [(i, b) for i, cc, b in gts if cc == cls]
        s += compute_ap(pc, gc, t)
    aps[t] = s / nc

mAP50 = aps[0.5]
mAP50_95 = float(np.mean(list(aps.values())))
print(f"BASELINE (zero-shot YOLO26n COCO):")
print(f"  mAP50    = {mAP50:.3f}")
print(f"  mAP50-95 = {mAP50_95:.3f}")
print(f"  Класів, які є в COCO: 6 з {nc}")