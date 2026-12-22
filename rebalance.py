from pathlib import Path
import random

MERGED = Path("dataset_merged")

def trim_prefix(prefix, target, split="train"):
    img_dir = MERGED / split / "images"
    lbl_dir = MERGED / split / "labels"
    imgs = sorted([p for p in img_dir.iterdir() if p.stem.startswith(prefix + "_")])
    if len(imgs) <= target:
        print(f"{prefix}/{split}: {len(imgs)} <= {target}, не чіпаю")
        return
    random.seed(42)
    keep = set(random.sample(imgs, target))
    removed = 0
    for p in imgs:
        if p not in keep:
            p.unlink()
            lbl = lbl_dir / (p.stem + ".txt")
            if lbl.exists():
                lbl.unlink()
            removed += 1
    print(f"{prefix}/{split}: було {len(imgs)}, видалено {removed}, залишилось {target}")

trim_prefix("bird", 2500, "train")
trim_prefix("bird", 400, "valid")
trim_prefix("snake", 1200, "train")