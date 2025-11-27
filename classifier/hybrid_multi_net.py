import cv2
import torch
from torchvision import transforms, models
from PIL import Image
from ultralytics import YOLO
import os

# -----------------------------
# CONFIGURATION
# -----------------------------
YOLO_WEIGHTS = '../runs/detect/train2/weights/best.pt'
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

# YOLO class index → coarse category mapping
YOLO_TO_CATEGORY = {
    0: 'pokemon',
    1: 'trainer',
    2: 'energy',
    3: 'markers',  # dice
    4: 'markers'   # marker
}

# Paths to trained ResNet models
MODEL_DIR = 'classifier/models'

# -----------------------------
# LOAD YOLO
# -----------------------------
yolo_model = YOLO(YOLO_WEIGHTS)

# -----------------------------
# LOAD ResNet models
# -----------------------------
resnet_models = {}
resnet_transforms = transforms.Compose([
    transforms.Resize((224,224)),
    transforms.ToTensor(),
    transforms.Normalize([0.485,0.456,0.406],
                         [0.229,0.224,0.225])
])

for cat_file in os.listdir(MODEL_DIR):
    if not cat_file.endswith('.pth'):
        continue
    cat_name = cat_file.replace('resnet_','').replace('.pth','')
    path = os.path.join(MODEL_DIR, cat_file)
    checkpoint = torch.load(path, map_location=DEVICE)
    model = models.resnet18(weights=None)
    num_ftrs = model.fc.in_features
    model.fc = torch.nn.Linear(num_ftrs, len(checkpoint['class_names']))
    model.load_state_dict(checkpoint['model_state_dict'])
    model.to(DEVICE)
    model.eval()
    resnet_models[cat_name] = {'model': model, 'classes': checkpoint['class_names']}

# -----------------------------
# VIDEO / CAMERA
# -----------------------------
cap = cv2.VideoCapture(0)

while True:
    ret, frame = cap.read()
    if not ret:
        break

    results = yolo_model(frame)

    # Collect crops per coarse category for batch inference
    category_crops = {cat: [] for cat in resnet_models.keys()}
    category_boxes = {cat: [] for cat in resnet_models.keys()}

    for result in results:
        boxes = result.boxes.xyxy.cpu().numpy()
        scores = result.boxes.conf.cpu().numpy()
        labels = result.boxes.cls.cpu().numpy()

        for bbox, score, yolo_cls in zip(boxes, scores, labels):
            if score < 0.5:
                continue

            yolo_cls = int(yolo_cls)
            if yolo_cls not in YOLO_TO_CATEGORY:
                continue

            coarse_category = YOLO_TO_CATEGORY[yolo_cls]

            if coarse_category not in resnet_models:
                continue

            x1, y1, x2, y2 = map(int, bbox)
            crop = frame[y1:y2, x1:x2]
            if crop.size == 0:
                continue

            img_pil = Image.fromarray(cv2.cvtColor(crop, cv2.COLOR_BGR2RGB))
            input_tensor = resnet_transforms(img_pil).unsqueeze(0)  # add batch dim
            category_crops[coarse_category].append(input_tensor)
            category_boxes[coarse_category].append((x1,y1,x2,y2))

    # -----------------------------
    # Batch inference per category
    # -----------------------------
    for cat, crops in category_crops.items():
        if len(crops) == 0:
            continue

        batch = torch.cat(crops, dim=0).to(DEVICE)
        model = resnet_models[cat]['model']
        class_names = resnet_models[cat]['classes']

        with torch.no_grad():
            outputs = model(batch)
            preds = torch.argmax(outputs, dim=1).cpu().numpy()

        # Draw results
        for (x1,y1,x2,y2), pred_idx in zip(category_boxes[cat], preds):
            class_name = class_names[pred_idx]
            cv2.rectangle(frame,(x1,y1),(x2,y2),(0,255,0),2)
            cv2.putText(frame,f"{cat}:{class_name}", (x1,y1-10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0,255,0),2)

    cv2.imshow("YOLO + Multi-ResNet (Batch)", frame)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
