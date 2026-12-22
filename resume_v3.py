from ultralytics import YOLO

if __name__ == "__main__":
    model = YOLO("runs/detect/runs/wildlife_v3_fox/weights/last.pt")
    model.train(resume=True)