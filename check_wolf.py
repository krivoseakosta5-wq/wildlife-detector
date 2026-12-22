from pathlib import Path
from collections import Counter

root = Path(r"C:\Users\Костя\wildlife-detector\extra_datasets\wolf")

for split in ["train", "valid"]:
    lbl_dir = root / split / "labels"
    img_dir = root / split / "images"
    if not lbl_dir.exists():
        print(f"{split}: немає {lbl_dir}")
        continue
    imgs = [p for p in img_dir.iterdir() if p.is_file()] if img_dir.exists() else []
    cnt = Counter()
    total_files = 0
    for f in lbl_dir.glob("*.txt"):
        total_files += 1
        for line in f.read_text(encoding="utf-8", errors="ignore").splitlines():
            parts = line.strip().split()
            if parts:
                try:
                    cnt[int(parts[0])] += 1
                except ValueError:
                    pass
    print(f"=== {split} ===")
    print(f"  images: {len(imgs)}, label files: {total_files}")
    print(f"  індекси класів у мітках: {dict(sorted(cnt.items()))}")