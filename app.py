import gradio as gr
from ultralytics import YOLO

MODEL_PATH = r"C:\Users\Костя\wildlife-detector\runs\detect\runs\wildlife_v3_fox\weights\best.pt"
model = YOLO(MODEL_PATH)

def detect(image, conf):
    if image is None:
        return None, "Будь ласка, завантаж фото, перетягни файл або зроби знімок вебкамерою."

    results = model.predict(image, conf=float(conf), device=0, verbose=False)
    r = results[0]

    annotated_bgr = r.plot()
    annotated_rgb = annotated_bgr[..., ::-1]

    if len(r.boxes) == 0:
        text = "Тварин не знайдено.\nСпробуй знизити поріг впевненості (наприклад, до 0.15) або взяти інше фото."
    else:
        lines = [f"Знайдено об'єктів: {len(r.boxes)}", ""]
        for box in r.boxes:
            cls_name = model.names[int(box.cls)]
            c = float(box.conf) * 100
            lines.append(f"• {cls_name} — {c:.1f}%")
        text = "\n".join(lines)

    return annotated_rgb, text

demo = gr.Interface(
    fn=detect,
    inputs=[
        gr.Image(
            label="Фото тварини (перетягни, вибери файл або зроби знімок вебкамерою)",
            type="numpy",
            sources=["upload", "webcam", "clipboard"],
        ),
        gr.Slider(
            minimum=0.05,
            maximum=0.90,
            value=0.25,
            step=0.05,
            label="Поріг впевненості (conf): менше — більше знахідок, більше — суворіше",
        ),
    ],
    outputs=[
        gr.Image(label="Результат із рамками"),
        gr.Textbox(label="Що знайдено", lines=10),
    ],
    title="🦁 Детектор диких тварин (YOLO26)",
    description="Завантаж фото або зроби знімок вебкамерою — модель намалює рамки та покаже вид і впевненість.",
)

if __name__ == "__main__":
    demo.launch(inbrowser=True)