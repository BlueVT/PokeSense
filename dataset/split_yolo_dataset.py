import os
import random
import shutil
from pathlib import Path

# Ratios for splitting
train_ratio = 0.7
val_ratio = 0.2
test_ratio = 0.1

dataset_root = Path("../dataset/dataset_yolo")

images_src = dataset_root / "images/train"
labels_src = dataset_root / "labels/train"

# Make output folders
splits = ["train", "val", "test"]
for split in splits:
    (dataset_root / f"images/{split}").mkdir(parents=True, exist_ok=True)
    (dataset_root / f"labels/{split}").mkdir(parents=True, exist_ok=True)

# Gather all images
image_files = sorted([f for f in os.listdir(images_src) if f.lower().endswith((".jpg", ".png", ".jpeg"))])

random.shuffle(image_files)

n = len(image_files)
train_end = int(n * train_ratio)
val_end = train_end + int(n * val_ratio)

train_files = image_files[:train_end]
val_files = image_files[train_end:val_end]
test_files = image_files[val_end:]

def move_pairs(files, split):
    for img in files:
        label = img.rsplit('.', 1)[0] + ".txt"

        shutil.move(str(images_src / img), str(dataset_root / f"images/{split}" / img))

        if (labels_src / label).exists():
            shutil.move(str(labels_src / label), str(dataset_root / f"labels/{split}" / label))
        else:
            print(f"WARNING: Missing label for {img}")

move_pairs(train_files, "train")
move_pairs(val_files, "val")
move_pairs(test_files, "test")

print("Dataset split complete:")
print("Train:", len(train_files))
print("Val:  ", len(val_files))
print("Test: ", len(test_files))
