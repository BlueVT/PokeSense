import os
import copy
import time
import json
import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import datasets, models, transforms
from torch.utils.data import DataLoader, Dataset
from PIL import Image
import matplotlib.pyplot as plt

DEVICE = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
BATCH_SIZE = 32
NUM_EPOCHS = 10
DATASET_DIR = 'classifier/cnn_dataset'
OUTPUT_MODELS_DIR = 'classifier/models'
os.makedirs(OUTPUT_MODELS_DIR, exist_ok=True)

COARSE_MAP = {
    'pokemon': ['Mew_Ex', 'Ralts'],
    'energy': ['Basic_Water_Energy', 'Basic_Psychic_Energy'],
    'trainer': ['Bravery_Charm', 'Ultra_Ball'],
    'markers': ['Fire_Marker', 'Poison_Marker', 'Dice']
}

DATA_TRANSFORMS = {
    'train': transforms.Compose([
        transforms.RandomResizedCrop(224),
        transforms.RandomHorizontalFlip(),
        transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406],
                             [0.229, 0.224, 0.225])
    ]),
    'val': transforms.Compose([
        transforms.Resize(256),
        transforms.CenterCrop(224),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406],
                             [0.229, 0.224, 0.225])
    ]),
    'test': transforms.Compose([
        transforms.Resize(256),
        transforms.CenterCrop(224),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406],
                             [0.229, 0.224, 0.225])
    ])
}

class CategoryFilteredImageFolder(Dataset):
    def __init__(self, root, coarse_category, transform=None):
        self.transform = transform
        allowed = COARSE_MAP[coarse_category]
        self.samples = []

        for split in ['train', 'val', 'test']:
            split_dir = os.path.join(root, split)
            if not os.path.exists(split_dir):
                continue

            for folder in os.listdir(split_dir):
                full_path = os.path.join(split_dir, folder)
                if not os.path.isdir(full_path):
                    continue

                cls_name = folder.split('_', 1)[-1]
                if cls_name not in allowed:
                    continue

                label = allowed.index(cls_name)

                for fname in os.listdir(full_path):
                    if fname.lower().endswith(('.jpg', '.png', '.jpeg')):
                        self.samples.append((os.path.join(full_path, fname), label))

        self.classes = allowed
        self.class_to_idx = {cls_name: i for i, cls_name in enumerate(self.classes)}

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        path, label = self.samples[idx]
        img = Image.open(path).convert('RGB')
        if self.transform:
            img = self.transform(img)
        return img, torch.tensor(label)


def train_resnet_category(coarse_category):
    print(f"\n=== Training ResNet for: {coarse_category} ===")

    # Load datasets
    datasets_filtered = {
        split: CategoryFilteredImageFolder(DATASET_DIR, coarse_category, DATA_TRANSFORMS[split])
        for split in ['train', 'val', 'test']
    }

    dataloaders = {
        split: DataLoader(datasets_filtered[split], batch_size=BATCH_SIZE,
                          shuffle=(split == 'train'))
        for split in ['train', 'val', 'test']
    }

    dataset_sizes = {split: len(datasets_filtered[split]) for split in ['train', 'val', 'test']}
    class_names = datasets_filtered['train'].classes
    num_classes = len(class_names)

    model = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)
    model.fc = nn.Linear(model.fc.in_features, num_classes)
    model = model.to(DEVICE)

    criterion = nn.CrossEntropyLoss()
    optimizer = optim.SGD(model.parameters(), lr=0.001, momentum=0.9)

    best_acc = 0.0
    best_wts = copy.deepcopy(model.state_dict())

    # NEW: Metric logging
    metrics = {
        "train_loss": [],
        "val_loss": [],
        "train_acc": [],
        "val_acc": []
    }

    for epoch in range(NUM_EPOCHS):
        print(f"\nEpoch {epoch+1}/{NUM_EPOCHS}")
        for phase in ['train', 'val']:
            model.train() if phase == 'train' else model.eval()

            running_loss = 0.0
            running_corrects = 0

            for inputs, labels in dataloaders[phase]:
                inputs = inputs.to(DEVICE)
                labels = labels.to(DEVICE)
                optimizer.zero_grad()

                with torch.set_grad_enabled(phase == 'train'):
                    outputs = model(inputs)
                    _, preds = torch.max(outputs, 1)
                    loss = criterion(outputs, labels)

                    if phase == 'train':
                        loss.backward()
                        optimizer.step()

                running_loss += loss.item() * inputs.size(0)
                running_corrects += torch.sum(preds == labels.data)

            epoch_loss = running_loss / dataset_sizes[phase]
            epoch_acc = running_corrects.double().item() / dataset_sizes[phase]

            print(f"{phase} Loss: {epoch_loss:.4f} Acc: {epoch_acc:.4f}")

            metrics[f"{phase}_loss"].append(epoch_loss)
            metrics[f"{phase}_acc"].append(epoch_acc)

            if phase == 'val' and epoch_acc > best_acc:
                best_acc = epoch_acc
                best_wts = copy.deepcopy(model.state_dict())

    # Save metrics JSON
    metrics_path = os.path.join(OUTPUT_MODELS_DIR, f"metrics_resnet_{coarse_category}.json")
    with open(metrics_path, "w") as f:
        json.dump(metrics, f, indent=4)
    print(f"Saved metrics to {metrics_path}")

    # Plot curves
    plt.figure()
    plt.plot(metrics["train_loss"], label="Train Loss")
    plt.plot(metrics["val_loss"], label="Val Loss")
    plt.legend()
    plt.title(f"Loss Curve - {coarse_category}")
    plt.savefig(os.path.join(OUTPUT_MODELS_DIR, f"{coarse_category}_loss_curve.png"))
    plt.close()

    plt.figure()
    plt.plot(metrics["train_acc"], label="Train Acc")
    plt.plot(metrics["val_acc"], label="Val Acc")
    plt.legend()
    plt.title(f"Accuracy Curve - {coarse_category}")
    plt.savefig(os.path.join(OUTPUT_MODELS_DIR, f"{coarse_category}_acc_curve.png"))
    plt.close()

    # Save model
    model.load_state_dict(best_wts)
    model_path = os.path.join(OUTPUT_MODELS_DIR, f"resnet_{coarse_category}.pth")
    torch.save({"model_state_dict": model.state_dict(),
                "class_names": class_names}, model_path)

    print(f"Saved trained model: {model_path}")
    print(f"Best Validation Accuracy: {best_acc:.4f}")


if __name__ == "__main__":
    for cat in ['pokemon', 'energy', 'trainer', 'markers']:
        train_resnet_category(cat)
