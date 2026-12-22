from pathlib import Path
p = Path("app.py")
t = p.read_text(encoding="utf-8")
t = t.replace("wildlife_v2_merged", "wildlife_v3_fox")
p.write_text(t, encoding="utf-8")
print("MODEL_PATH -> wildlife_v3_fox")