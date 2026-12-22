import shutil
import yaml
import random
from pathlib import Path

random.seed(42)

BASE = Path(r"C:\Users\Костя\wildlife-detector")
BASE_DS = BASE / "dataset"
EXTRA = BASE / "extra_datasets"
OUT = BASE / "dataset_merged"

SOURCES = [
    ("base", BASE_DS),
    ("bird", EXTRA / "bird"),
    ("fox", EXTRA / "fox"),
    ("fox_extra", EXTRA / "fox_extra"),
    ("snake", EXTRA / "snake"),
    ("wild_boar", EXTRA / "wild_boar"),
    ("wolf", EXTRA / "wolf"),
]

def normalize(raw_name, ds_key):
    low = str(raw_name).lower().strip()
    if ds_key == "snake":
        return "Snake"
    if ds_key == "wolf":
        if "loup" in low or "wolf" in low:
            return "Wolf"
        return None   # ігноруємо всі інші класи у вовчому датасеті
    if "fox" in low or "renard" in low:
        return "Fox"
    if "wolf" in low or "loup" in low:
        return "Wolf"
    if "boar" in low or "sanglier" in low:
        return "Wild_Boar"
    if "bird" in low:
        return "Bird"
    return str(raw_name).strip()

def load_names(ds_root):
    y = ds_root / "data.yaml"
    if not y.exists():
        ys = list(ds_root.rglob("data.yaml"))
        if ys:
            y = ys[0]
        else:
            return []
    data = yaml.safe_load(y.read_text(encoding="utf-8"))
    names = data.get("names")
    if isinstance(names, dict):
        return [names[k] for k in sorted(names, key=lambda x: int(x) if str(x).isdigit() else x)]
    return list(names) if names else []

def find_split_images(ds_root, split_candidates):
    cands = [c.lower() for c in split_candidates]
    for s in split_candidates:
        p = ds_root / s / "images"
        if p.is_dir() and any(p.iterdir()):
            return p, p.parent / "labels"
    for p in ds_root.rglob("images"):
        if p.is_dir() and p.parent.name.lower() in cands and any(p.iterdir()):
            return p, p.parent / "labels"
    return None, None

global_names = []
name_to_idx = {}
sources_info = []

for ds_key, ds_root in SOURCES:
    if not ds_root.exists():
        print(f"SKIP {ds_key}: {ds_root} not found")
        continue
    raw_names = load_names(ds_root)
    if not raw_names:
        print(f"SKIP {ds_key}: no data.yaml / names")
        continue
    mapped_names = [normalize(n, ds_key) for n in raw_names]
    for m in mapped_names:
        if m is not None and m not in name_to_idx:
            name_to_idx[m] = len(global_names)
            global_names.append(m)
    sources_info.append((ds_key, ds_root, mapped_names))
    uniq = sorted({m for m in mapped_names if m is not None})
    print(f"{ds_key}: raw classes={len(raw_names)} -> mapped={uniq}")

print("\nGLOBAL CLASSES:", global_names)
print("nc =", len(global_names))

for split in ["train", "valid"]:
    (OUT / split / "images").mkdir(parents=True, exist_ok=True)
    (OUT / split / "labels").mkdir(parents=True, exist_ok=True)

total_images = 0
total_nonempty = 0
wolf_train = 0
wolf_valid = 0
skipped = 0

for ds_key, ds_root, mapped_names in sources_info:
    for out_split, candidates in [("train", ["train"]), ("valid", ["valid", "val"])]:
        img_dir, lbl_dir = find_split_images(ds_root, candidates)
        if not img_dir:
            print(f"  [{ds_key}] {out_split}: NOT FOUND")
            continue
        exts = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
        imgs = sorted([p for p in img_dir.iterdir() if p.is_file() and p.suffix.lower() in exts])
        print(f"  [{ds_key}] {out_split}: {len(imgs)} images  <- {img_dir}")
        kept = 0
        for i, img_path in enumerate(imgs):
            src_lbl = (lbl_dir / (img_path.stem + ".txt")) if (lbl_dir and lbl_dir.exists()) else None
            lines_out = []
            if src_lbl and src_lbl.exists():
                for line in src_lbl.read_text(encoding="utf-8", errors="ignore").splitlines():
                    parts = line.strip().split()
                    if len(parts) < 5:
                        continue
                    try:
                        old_idx = int(parts[0])
                    except ValueError:
                        continue
                    if old_idx < 0 or old_idx >= len(mapped_names):
                        continue
                    g_name = mapped_names[old_idx]
                    if g_name is None:
                        continue
                    new_idx = name_to_idx[g_name]
                    lines_out.append(" ".join([str(new_idx)] + parts[1:5]))

            if ds_key == "wolf":
                if not lines_out:
                    skipped += 1
                    continue
                target_split = "valid" if random.random() < 0.10 else "train"
            else:
                target_split = out_split

            new_stem = f"{ds_key}_{target_split}_{i:06d}"
            new_img = OUT / target_split / "images" / (new_stem + img_path.suffix.lower())
            shutil.copy2(img_path, new_img)
            new_lbl = OUT / target_split / "labels" / (new_stem + ".txt")
            new_lbl.write_text("\n".join(lines_out), encoding="utf-8")
            total_images += 1
            kept += 1
            if lines_out:
                total_nonempty += 1
            if ds_key == "wolf":
                if target_split == "train":
                    wolf_train += 1
                else:
                    wolf_valid += 1
        print(f"    kept: {kept}")

print(f"\nCopied images: {total_images}")
print(f"Non-empty labels: {total_nonempty}")
print(f"Wolf train: {wolf_train}, Wolf valid: {wolf_valid}, skipped wolf noise: {skipped}")

out_yaml = {
    "path": str(OUT).replace("\\", "/"),
    "train": "train/images",
    "val": "valid/images",
    "nc": len(global_names),
    "names": global_names,
}
(OUT / "data.yaml").write_text(yaml.dump(out_yaml, allow_unicode=True, sort_keys=False), encoding="utf-8")
print("\n=== dataset_merged/data.yaml ===")
print((OUT / "data.yaml").read_text(encoding="utf-8"))