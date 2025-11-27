# train_yolo.py
from ultralytics import YOLO


def main():
    # Load YOLOv8 model
    model = YOLO("yolov8m.pt")  # medium model for good accuracy

    # Train
    model.train(
        data="pokemon.yaml",
        epochs=100,
        imgsz=640,
        batch=16,
        device=0,  # Use GPU
        workers=4,
        patience=50
    )

    print("\nTraining complete!")
    print("Best weights saved at: runs/detect/train/weights/best.pt")


if __name__ == "__main__":
    main()
