from pathlib import Path

root = Path("dataset_merged")

print("=== СТРУКТУРА dataset_merged ===")
for p in sorted(root.rglob("*")):
    depth = len(p.relative_to(root).parts) - 1
    if depth > 2:
        continue
    if p.is_dir():
        print("  " * depth + f"[DIR]  {p.name}/")
    else:
        print("  " * depth + f"[FILE] {p.name}")

print("\n=== КІЛЬКІСТЬ ФАЙЛІВ ===")
for split in ["train", "valid"]:
    img_dir = root / split / "images"
    lbl_dir = root / split / "labels"
    imgs = list(img_dir.glob("*")) if img_dir.exists() else []
    lbls = list(lbl_dir.glob("*.txt")) if lbl_dir.exists() else []
    print(f"  {split}/images : {len(imgs)} файлів")
    print(f"  {split}/labels : {len(lbls)} файлів")

print("\n=== data.yaml ===")
dy = root / "data.yaml"
print(dy.read_text(encoding="utf-8"))