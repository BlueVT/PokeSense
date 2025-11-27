from ultralytics import YOLO
from torchsummary import summary

# Load the trained model weights (e.g., 'best.pt' from your training run)
model = YOLO('../runs/detect/train2/weights/best.pt')

# Generate a summary of the model
model.info()