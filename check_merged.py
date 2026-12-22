from pathlib import Path
from collections import Counter

root = Path("dataset_merged")
for split in ["train", "valid"]:
    img_dir = root / split / "images"
    lbl_dir = root / split / "labels"
    imgs = list(img_dir.glob("*")) if img_dir.exists() else []
    fox_imgs = [p for p in imgs if p.stem.startswith("fox_extra_")]
    print(f"{split}: всього {len(imgs)} зобр., з fox_extra: {len(fox_imgs)}")