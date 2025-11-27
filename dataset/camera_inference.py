# camera_inference.py
import cv2
from ultralytics import YOLO

def main():
    # Load the trained YOLOv8 model
    model = YOLO("../runs/detect/train2/weights/best.pt")

    # Open webcam
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("Cannot open webcam")
        return

    print("Press 'Q' to quit")

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        # Run YOLO inference (stream=True for faster detection)
        results = model(frame, stream=True)

        # Draw results
        for r in results:
            for box in r.boxes:
                x1, y1, x2, y2 = box.xyxy[0].cpu().numpy().astype(int)
                cls_id = int(box.cls[0])
                conf = float(box.conf[0])
                name = model.names[cls_id]

                # Draw box and label
                cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
                cv2.putText(frame, f"{name} {conf:.2f}", (x1, y1-10),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0,255,0), 2)

        # Show live frame
        cv2.imshow("YOLOv8 Live Detection", frame)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()
