import torch
import torchvision.transforms as transforms
from PIL import Image
import os
import glob
import shutil
import torchvision.models as models
import torch.nn as nn

# --- Configuration ---
MODEL_PATH = 'classifier\\best_fine_grained_model.pth'
IMAGE_FOLDER_SOURCE = 'classifier\\extracted\\' + 'pokemon'  # Change the folder to source from
SORTED_DESTINATION_BASE = 'classifier\\separated'

# The class names must match the order the model was trained with
# (The order printed in the train log: ['dice', 'energy_A', 'energy_B', ...])
CLASS_NAMES = ['dice', 'energy_A', 'energy_B', 'marker_A', 'marker_B', 
               'pokemon_A', 'pokemon_B', 'trainer_A', 'trainer_B']
NUM_CLASSES = len(CLASS_NAMES)

device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

def load_model(model_path, num_classes, device):
    """Loads the trained ResNet-18 model structure and weights."""
    model = models.resnet18(weights=None) # Start with empty structure
    num_ftrs = model.fc.in_features
    model.fc = nn.Linear(num_ftrs, num_classes)
    
    model.load_state_dict(torch.load(model_path, map_location=device))
    model = model.to(device)
    model.eval() # Set to evaluation mode
    return model

def preprocess_image(image_path):
    """Applies the same transforms as the validation/test set."""
    preprocess = transforms.Compose([
        transforms.Resize(256),
        transforms.CenterCrop(224),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    ])
    image = Image.open(image_path).convert("RGB")
    return preprocess(image).unsqueeze(0) # Add batch dimension

def sort_images_automatically():
    model = load_model(MODEL_PATH, NUM_CLASSES, device)
    
    if not os.path.exists(SORTED_DESTINATION_BASE):
        os.makedirs(SORTED_DESTINATION_BASE)
        
    image_files = glob.glob(os.path.join(IMAGE_FOLDER_SOURCE, '*.jpg'))
    print(f"Found {len(image_files)} images to sort.")

    for img_path in image_files:
        try:
            image_tensor = preprocess_image(img_path).to(device)
            
            with torch.no_grad():
                outputs = model(image_tensor)
                _, predicted_idx = torch.max(outputs, 1)
                predicted_class_name = CLASS_NAMES[predicted_idx.item()]
                
            # Define destination path
            destination_folder = os.path.join(SORTED_DESTINATION_BASE, predicted_class_name)
            if not os.path.exists(destination_folder):
                os.makedirs(destination_folder)
                
            destination_path = os.path.join(destination_folder, os.path.basename(img_path))
            
            # Move the file
            shutil.move(img_path, destination_path)
            print(f"Moved {os.path.basename(img_path)} to {predicted_class_name} folder.")

        except Exception as e:
            print(f"Could not process {img_path}: {e}")

if __name__ == '__main__':
    sort_images_automatically()
