from ultralytics import YOLO
import tkinter as tk
from tkinter import filedialog
from PIL import Image
import numpy as np
import os

if __name__ == "__main__":
    # 1. Вікно вибору фото
    root = tk.Tk()
    root.withdraw()
    img_path = filedialog.askopenfilename(
        title="Вибери фото тварини",
        filetypes=[("Зображення", "*.jpg *.jpeg *.png *.bmp *.webp")]
    )
    if not img_path:
        print("Фото не вибрано — вихід.")
        raise SystemExit

    # 2. Завантажуємо твою навчену модель
    model = YOLO(r"C:\Users\Костя\wildlife-detector\runs\detect\runs\wildlife_v1\weights\best.pt")

    # 3. Аналізуємо фото
    results = model.predict(img_path, conf=0.25, device=0)

    # 4. Малюємо рамки й підписи
    annotated_bgr = results[0].plot()
    annotated_rgb = annotated_bgr[..., ::-1]   # BGR -> RGB для PIL

    # 5. Зберігаємо поруч у поточній папці
    out_path = os.path.abspath("result_detected.jpg")
    Image.fromarray(annotated_rgb).save(out_path)

    # 6. Друкуємо, що знайдено
    print("\nЩо знайдено на фото:")
    if len(results[0].boxes) == 0:
        print("  Нічого не знайдено (спробуй conf=0.15 або інше фото)")
    for box in results[0].boxes:
        cls_name = model.names[int(box.cls)]
        confidence = float(box.conf) * 100
        print(f"  - {cls_name}: {confidence:.1f}%")

    print("\nРезультат збережено:", out_path)
    os.startfile(out_path)