import os
import shutil

RAW_DATASET = "pokemon_dataset"        # your existing folder
YOLO_DATASET = "dataset_yolo"          # new YOLO folder

# Create YOLO folder structure
folders = [
    f"{YOLO_DATASET}/images/train",
    f"{YOLO_DATASET}/images/val",
    f"{YOLO_DATASET}/images/test",
    f"{YOLO_DATASET}/labels/train",
    f"{YOLO_DATASET}/labels/val",
    f"{YOLO_DATASET}/labels/test"
]

for folder in folders:
    os.makedirs(folder, exist_ok=True)

# Recursively gather all image paths from raw dataset
all_images = []
for root, dirs, files in os.walk(RAW_DATASET):
    for file in files:
        if file.lower().endswith((".jpg", ".jpeg", ".png")):
            full_path = os.path.join(root, file)
            all_images.append(full_path)

print(f"Found {len(all_images)} images.")

# Copy all raw images into YOLO train folder
for img_path in all_images:
    file_name = os.path.basename(img_path)
    dest_path = os.path.join(YOLO_DATASET, "images/train", file_name)

    # Avoid overwriting files with the same name
    if os.path.exists(dest_path):
        base, ext = os.path.splitext(file_name)
        counter = 1
        new_name = f"{base}_{counter}{ext}"
        while os.path.exists(os.path.join(YOLO_DATASET, "images/train", new_name)):
            counter += 1
            new_name = f"{base}_{counter}{ext}"
        dest_path = os.path.join(YOLO_DATASET, "images/train", new_name)

    shutil.copy(img_path, dest_path)

print("\nYOLO dataset folder created successfully!")
print("Label **dataset_yolo/images/train/** with LabelImg")
print("Save labels into **dataset_yolo/labels/train/**")
