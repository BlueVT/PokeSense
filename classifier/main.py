import os
from PIL import Image
import glob

def extract_yolo_objects(image_path, annotation_path, base_output_dir, classes):
    """
    Extracts objects from an image based on YOLO format annotations and saves them 
    into class-specific subfolders.
    """
    if not os.path.exists(base_output_dir):
        os.makedirs(base_output_dir)

    img = Image.open(image_path)
    img_width, img_height = img.size
    
    # Get only the name without extension for base filename
    base_name = os.path.splitext(os.path.basename(image_path))[0] 

    try:
        with open(annotation_path, 'r') as f:
            annotations = f.readlines()
    except FileNotFoundError:
        print(f"Annotation file not found for {os.path.basename(image_path)}")
        return

    print(f"\nProcessing {os.path.basename(image_path)}...")
    for i, line in enumerate(annotations):
        try:
            class_id_str, x_center_norm, y_center_norm, width_norm, height_norm = line.strip().split()
            
            class_id = int(class_id_str)
            
            # Determine class name and create class-specific output path
            class_name = classes[class_id] if class_id < len(classes) else f"unknown_class_{class_id}"
            
            # Define the specific folder for this class
            class_output_dir = os.path.join(base_output_dir, class_name)
            if not os.path.exists(class_output_dir):
                os.makedirs(class_output_dir) # Create folder if it doesn't exist

            # Convert normalized coordinates to pixels
            x_center = float(x_center_norm) * img_width
            y_center = float(y_center_norm) * img_height
            width = float(width_norm) * img_width
            height = float(height_norm) * img_height

            x1 = int(x_center - width / 2)
            y1 = int(y_center - height / 2)
            x2 = int(x_center + width / 2)
            y2 = int(y_center + height / 2)
            
            x1, y1 = max(0, x1), max(0, y1)
            x2, y2 = min(img_width, x2), min(img_height, y2)

            # Crop and save
            cropped_img = img.crop((x1, y1, x2, y2))
            
            # Save the cropped image with a unique name in its class folder
            output_filename = f"{base_name}_obj{i+1}.jpg"
            output_path = os.path.join(class_output_dir, output_filename)
            cropped_img.save(output_path)
            # print(f"  Saved: {output_path}")

        except ValueError as e:
            print(f"Error parsing line {i+1} in {annotation_path}: {e}")

# --- Setup Configuration ---

# Define your classes (0-indexed)
CLASSES = ['pokemon', 'trainer', 'energy', 'dice', 'marker']

# Define folder paths
IMAGE_FOLDER = 'dataset\\dataset_yolo\\images\\train'
LABEL_FOLDER = 'dataset\\dataset_yolo\\labels\\train'
BASE_OUTPUT_FOLDER = 'classifier\\extracted'

# Use glob to find all image files
image_files = glob.glob(os.path.join(IMAGE_FOLDER, '*.jpg'))

for img_path in image_files:
    # Get the base filename without extension
    base_filename_no_ext = os.path.splitext(os.path.basename(img_path))[0]
    
    # Construct the expected path for the corresponding annotation file (.txt)
    annotation_path = os.path.join(LABEL_FOLDER, f"{base_filename_no_ext}.txt")
    
    # Check if the annotation file actually exists before processing
    if os.path.exists(annotation_path):
        extract_yolo_objects(
            img_path,
            annotation_path,
            BASE_OUTPUT_FOLDER,
            CLASSES
        )
    else:
        print(f"\nSkipping {os.path.basename(img_path)}: No matching {base_filename_no_ext}.txt found.")

print("\nProcessing complete.")
