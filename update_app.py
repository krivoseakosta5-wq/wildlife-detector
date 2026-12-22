from pathlib import Path

p = Path("app.py")
t = p.read_text(encoding="utf-8")
t = t.replace("wildlife_v1", "wildlife_v2_merged")
p.write_text(t, encoding="utf-8")
print("Оновлено MODEL_PATH на wildlife_v2_merged")