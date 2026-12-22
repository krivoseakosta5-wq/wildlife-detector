from ultralytics import YOLO

if __name__ == "__main__":
    model = YOLO("runs/detect/runs/wildlife_v2_merged/weights/best.pt")
    model.train(
        data="dataset_merged/data.yaml",
        epochs=20,
        imgsz=800,
        batch=4,
        device=0,
        workers=2,
        optimizer="AdamW",
        lr0=0.0005,
        freeze=5,
        project="runs",
        name="wildlife_v3_fox",
        patience=8,
        plots=True,
        cos_lr=True,
    )