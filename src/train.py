import torch
import torch.nn as nn
from torchvision import models
import pandas as pd
from datasets import load_dataset
from torch.utils.data import DataLoader
from torchvision import transforms
from geoguessr_dataset import GeoGuessrDataset, class_to_index
from pathlib import Path

weights = models.ResNet18_Weights.DEFAULT
model = models.resnet18(weights=weights)

# Freeze the entire ResNet18 backbone
for param in model.parameters():
    param.requires_grad = False

# Unfreeze the final ResNet block
for param in model.layer4.parameters():
    param.requires_grad = True

# Replace the classifier with our 25-country classifier
model.fc = nn.Linear(512, 25)

assert len(class_to_index) == 25

""" for name, param in model.named_parameters():
    if param.requires_grad:
        # These are the trainable parameters in the new layer
        print(name) """

""" Adam: optimization algorithm to adjust weights & reduce loss
lr: learning rate (how much to adjust weights by) """
optimizer = torch.optim.Adam([
    {"params": model.layer4.parameters(), "lr": 0.00001},
    {"params": model.fc.parameters(), "lr": 0.001}
])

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

# need help understanding lowkey
def extract_features(model, data_loader):
    model.eval()

    feature_extractor = nn.Sequential(*list(model.children())[:-1]) # Remove the last layer (classifier)

    all_features = []
    all_labels = []

    with torch.no_grad():
        for images, labels in data_loader:
            features = feature_extractor(images)
            features = torch.flatten(features, start_dim=1)

            all_features.append(features)
            all_labels.append(labels)

    all_features = torch.cat(all_features)
    all_labels = torch.cat(all_labels)

    return all_features, all_labels

def main():
    # Load metadata
    train_metadata = pd.read_csv("../data/processed/train.csv")
    val_metadata = pd.read_csv("../data/processed/validation.csv")

    # Load original images
    image_dataset = load_dataset(
        "Reubencf/streetview-global",
        split="train"
    )

    # Define image transformations
    transform = transforms.Compose([
        transforms.Resize(256),
        transforms.CenterCrop(224),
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

    checkpoint_dir = Path("../models")
    checkpoint_dir.mkdir(parents=True, exist_ok=True)

    best_val_accuracy = 0.0

    for epoch in range(num_epochs):
        train_loss = train_one_epoch(model, train_loader, criterion, optimizer)
        val_loss, val_accuracy = eval(model, val_loader, criterion)

        print(
            f"Epoch [{epoch + 1}/{num_epochs}]\nTrain Loss: {train_loss:.4f}\nVal Loss: {val_loss:.4f}\nVal Accuracy: {val_accuracy:.2%}"
        )

        if val_accuracy > best_val_accuracy:
            best_val_accuracy = val_accuracy

            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "class_to_index": class_to_index,
                },
                checkpoint_dir / "best_model_finetuned.pth"
            )

if __name__ == "__main__":
    main()

