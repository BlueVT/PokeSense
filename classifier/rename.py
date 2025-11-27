import os

# Path to your classifier dataset
BASE_DIR = "classifier/cnn_dataset"

# Correct class order your CNN expects
TARGET_ORDER = [
    'Basic_Water_Energy',
    'Basic_Psychic_Energy',
    'Mew_Ex',
    'Ralts',
    'Bravery_Charm',
    'Ultra_Ball',
    'Fire_Marker',
    'Poison_Marker',
    'Dice'
]

print("Renaming folders to enforce correct class order...\n")

for split in ['train', 'val', 'test']:
    split_path = os.path.join(BASE_DIR, split)

    # Get current folders
    current_folders = sorted(os.listdir(split_path))

    print(f"Processing: {split_path}")
    print("Current folders:", current_folders)

    # Rename each folder to "index_classname"
    for idx, class_name in enumerate(TARGET_ORDER):
        old_path = os.path.join(split_path, class_name)
        new_name = f"{idx}_{class_name}"
        new_path = os.path.join(split_path, new_name)

        if os.path.exists(old_path):
            print(f" Renaming: {old_path} -> {new_path}")
            os.rename(old_path, new_path)
        else:
            print(f" WARNING: Folder missing: {old_path}")

    print()

print("\nDone! Your dataset now loads classes in the correct order:")
for i, name in enumerate(TARGET_ORDER):
    print(f"{i}: {name}")
