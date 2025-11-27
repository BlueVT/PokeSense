import cv2
import os
import random
from ultralytics import YOLO
from datetime import datetime

# --- Configuration ---
YOLO_WEIGHTS = '../runs/detect/train2/weights/best.pt'
SAVE_DIR = 'classifier/cnn_dataset'
CAMERA_ID = 0
MAX_IMAGES = 1000  # collected PER class

# Your class labels
SUBTYPES = [
    'Basic_Water_Energy', 'Basic_Psychic_Energy', 'Mew_Ex', 'Ralts',
    'Bravery_Charm', 'Ultra_Ball', 'Fire_Marker', 'Poison_Marker', 'Dice'
]

# Make the full dataset structure
for split in ['train', 'val', 'test']:
    for subtype in SUBTYPES:
        os.makedirs(os.path.join(SAVE_DIR, split, subtype), exist_ok=True)

# Load YOLO model
model = YOLO(YOLO_WEIGHTS)

cap = cv2.VideoCapture(CAMERA_ID)

for SUBTYPE in SUBTYPES:

    print(f"\n--- Capture {SUBTYPE} ---")
    input("Place object. Press Enter to start...")

    images = []
    count = 0

    while count < MAX_IMAGES:
        ret, frame = cap.read()
        if not ret:
            print("Camera error")
            break

        results = model(frame)

        for r in results:
            boxes = r.boxes.xyxy.cpu().numpy()

            for box in boxes:
                x1, y1, x2, y2 = map(int, box)
                crop = frame[y1:y2, x1:x2]

                if crop.size == 0:
                    continue

                images.append(crop)
                count += 1
                print(f"[{count}/{MAX_IMAGES}] captured.")

                if count >= MAX_IMAGES:
                    break

        cv2.imshow('Camera', frame)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    print(f"Collected {len(images)} images for {SUBTYPE}")

    # ---- Split and Save ----
    random.shuffle(images)

    train_end = int(0.7 * len(images))
    val_end   = int(0.9 * len(images))

    splits = {
        'train': images[:train_end],
        'val':   images[train_end:val_end],
        'test':  images[val_end:]
    }

    for split_name, split_imgs in splits.items():
        for img in split_imgs:
            ts = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
            filename = f"{SUBTYPE}_{ts}.jpg"
            save_path = os.path.join(SAVE_DIR, split_name, SUBTYPE, filename)
            cv2.imwrite(save_path, img)

    print(f"Saved into train/val/test for {SUBTYPE}")

cap.release()
cv2.destroyAllWindows()

print("\nDataset collection complete!")
