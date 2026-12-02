
import torch
import torch.nn as nn
from torchvision import models
import pandas as pd
from datasets import load_dataset
from torch.utils.data import DataLoader
from torchvision import transforms
from PIL import Image
from geoguessr_dataset import GeoGuessrDataset, class_to_index
from pathlib import Path


# Define project paths
PROJECT_ROOT = Path(__file__).resolve().parents[1]

DATA_DIR = PROJECT_ROOT / "data" / "processed"
MODEL_DIR = PROJECT_ROOT / "models"


weights = models.ResNet18_Weights.DEFAULT
model = models.resnet18(weights=weights)

# Freeze the entire ResNet18 backbone
for param in model.parameters():
    param.requires_grad = False

# Unfreeze the final ResNet layer (Layer 4)
for param in model.layer4.parameters():
    param.requires_grad = True

# Replace the classifier with our 25-country classifier
model.fc = nn.Linear(512, 25)

assert len(class_to_index) == 25


optimizer = torch.optim.Adam([
    {"params": model.layer4.parameters(), "lr": 0.00001},
    {"params": model.fc.parameters(), "lr": 0.001}
])


# Preserve the entire image while fitting it inside a 224x224 square
def letterbox(image, size=224):
    image = image.convert("RGB")
    image.thumbnail((size, size), Image.Resampling.BILINEAR)

    background = Image.new("RGB", (size, size), (0, 0, 0))

    x = (size - image.width) // 2
    y = (size - image.height) // 2

    background.paste(image, (x, y))

    return background


def train_one_epoch(model, train_loader, criterion, optimizer):
    model.train()

    # Keep the frozen layers in evaluation mode
    model.bn1.eval()
    model.layer1.eval()
    model.layer2.eval()
    model.layer3.eval()

    total_loss = 0

    for images, labels in train_loader:
        optimizer.zero_grad()

        outputs = model(images)

        loss = criterion(outputs, labels)
        loss.backward()

        optimizer.step()

        total_loss += loss.item()

    avg_loss = total_loss / len(train_loader)

    return avg_loss


def eval(model, data_loader, criterion):
    model.eval()

    total_loss = 0
    correct = 0
    total = 0

    with torch.no_grad():
        for images, labels in data_loader:
            outputs = model(images)

            loss = criterion(outputs, labels)
            total_loss += loss.item()

            predictions = outputs.argmax(dim=1)

            correct += (predictions == labels).sum().item()
            total += labels.size(0)

    avg_loss = total_loss / len(data_loader)
    accuracy = correct / total

    return avg_loss, accuracy


def main():
    # Load metadata
    train_metadata = pd.read_csv(DATA_DIR / "train.csv")
    val_metadata = pd.read_csv(DATA_DIR / "validation.csv")

    # Load original images
    image_dataset = load_dataset(
        "Reubencf/streetview-global",
        split="train"
    )

    # Apply letterboxing and ImageNet normalization
    transform = transforms.Compose([
        transforms.Lambda(letterbox),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225]
        )
    ])

    # Create PyTorch datasets
    train_dataset = GeoGuessrDataset(
        train_metadata, image_dataset, class_to_index, transform
    )

    val_dataset = GeoGuessrDataset(
        val_metadata, image_dataset, class_to_index, transform
    )

    # Create DataLoaders
    train_loader = DataLoader(
        train_dataset,
        batch_size=32,
        shuffle=True,
        num_workers=0
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=32,
        shuffle=False,
        num_workers=0
    )

    criterion = nn.CrossEntropyLoss()

    num_epochs = 10

    MODEL_DIR.mkdir(parents=True, exist_ok=True)

    best_val_accuracy = 0.0

    for epoch in range(num_epochs):
        train_loss = train_one_epoch(
            model, train_loader, criterion, optimizer
        )

        val_loss, val_accuracy = eval(
            model, val_loader, criterion
        )

        print(
            f"Epoch [{epoch + 1}/{num_epochs}]\n"
            f"Train Loss: {train_loss:.4f}\n"
            f"Val Loss: {val_loss:.4f}\n"
            f"Val Accuracy: {val_accuracy:.2%}"
        )

        if val_accuracy > best_val_accuracy:
            best_val_accuracy = val_accuracy

            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "class_to_index": class_to_index,
                },
                MODEL_DIR / "best_model_letterbox_layer4.pth"
            )


if __name__ == "__main__":
    main()
