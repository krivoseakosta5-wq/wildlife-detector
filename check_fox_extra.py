from pathlib import Path
from collections import Counter

root = Path(r"C:\Users\Костя\wildlife-detector\extra_datasets\fox_extra")
print("=== Папки ===")
for p in sorted(root.rglob("*")):
    if p.is_dir():
        print(" ", p.relative_to(root))

print("\n=== Файли ===")
for split in ["train", "valid", "test"]:
    img_dir = root / split / "images"
    lbl_dir = root / split / "labels"
    if not img_dir.exists():
        continue
    imgs = list(img_dir.glob("*"))
    lbls = list(lbl_dir.glob("*.txt")) if lbl_dir.exists() else []
    cnt = Counter()
    for f in lbls:
        for line in f.read_text(encoding="utf-8", errors="ignore").splitlines():
            parts = line.strip().split()
            if parts:
                try:
                    cnt[int(parts[0])] += 1
                except ValueError:
                    pass
    print(f"  {split}: {len(imgs)} зобр., {len(lbls)} міток, класи в мітках: {dict(sorted(cnt.items()))}")

dy = root / "data.yaml"
if dy.exists():
    print("\n=== data.yaml ===")
    print(dy.read_text(encoding="utf-8"))
else:
    print("\n⚠ data.yaml НЕМАЄ — треба створити")