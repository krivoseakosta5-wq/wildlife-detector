from ultralytics import YOLO

if __name__ == "__main__":
    model = YOLO("runs/detect/runs/wildlife_v2_merged/weights/last.pt")
    model.train(resume=True)