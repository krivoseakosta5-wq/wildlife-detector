from ultralytics import YOLO

if __name__ == "__main__":
    model = YOLO("runs/detect/runs/wildlife_v1/weights/best.pt")
    model.train(
        data="dataset_merged/data.yaml",
        epochs=25,
        imgsz=640,
        batch=4,
        device=0,
        workers=2,
        optimizer="AdamW",
        lr0=0.001,
        freeze=10,
        project="runs",
        name="wildlife_v2_merged",
        patience=8,
        plots=True,
        cos_lr=True,
    )