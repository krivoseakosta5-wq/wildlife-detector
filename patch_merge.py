from pathlib import Path
p = Path("merge_datasets.py")
t = p.read_text(encoding="utf-8")
if "fox_extra" not in t:
    t = t.replace('("fox", EXTRA / "fox"),', '("fox", EXTRA / "fox"),\n    ("fox_extra", EXTRA / "fox_extra"),')
    p.write_text(t, encoding="utf-8")
    print("Patched: fox_extra додано в SOURCES")
else:
    print("Вже є fox_extra")