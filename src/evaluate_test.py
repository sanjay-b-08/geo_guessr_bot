
import torch
import torch.nn as nn
from torchvision import models, transforms
import pandas as pd
from datasets import load_dataset
from torch.utils.data import DataLoader
from sklearn.metrics import (
    confusion_matrix,
    classification_report,
    ConfusionMatrixDisplay
)
from geoguessr_dataset import GeoGuessrDataset
import matplotlib.pyplot as plt
from pathlib import Path

# Set project paths
PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data" / "processed"
MODEL_DIR = PROJECT_ROOT / "models"

# Load pretrained ResNet18 architecture
weights = models.ResNet18_Weights.DEFAULT
model = models.resnet18(weights=weights)

# Replace the original 1,000-class layer with our 25-class layer
model.fc = nn.Linear(512, 25)

# Load our selected Layer4 + FC checkpoint
checkpoint = torch.load(
    MODEL_DIR / "best_model_finetuned.pth",
    map_location="cpu",
    weights_only=True
)

model.load_state_dict(checkpoint["model_state_dict"])
model.eval()

# Get the country mapping
class_to_index = checkpoint["class_to_index"]

idx_to_class = {
    index: country
    for country, index in class_to_index.items()
}


def main():
    # Load test metadata
    test_metadata = pd.read_csv(
        DATA_DIR / "test.csv"
    )

    # Load original image dataset
    image_dataset = load_dataset(
        "Reubencf/streetview-global",
        split="train"
    )

    # Apply the same transformations used during training
    transform = transforms.Compose([
        transforms.Resize(256),
        transforms.CenterCrop(224),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225]
        )
    ])

    # Create test dataset
    test_dataset = GeoGuessrDataset(
        test_metadata,
        image_dataset,
        class_to_index,
        transform
    )

    # Create DataLoader
    test_loader = DataLoader(
        test_dataset,
        batch_size=32,
        shuffle=False,
        num_workers=0
    )

    # Generate predictions
    all_predictions = []
    all_labels = []

    model.eval()

    with torch.no_grad():
        for images, labels in test_loader:
            outputs = model(images)
            predictions = outputs.argmax(dim=1)

            all_predictions.extend(predictions.tolist())
            all_labels.extend(labels.tolist())

    # Get country names in the correct index order
    class_names = [
        idx_to_class[i]
        for i in range(len(idx_to_class))
    ]

    print(f"\nNumber of test images: {len(all_labels)}")

    # Classification report
    print("\nTest Classification Report:")
    print(classification_report(
        all_labels,
        all_predictions,
        labels=list(range(len(class_names))),
        target_names=class_names,
        zero_division=0
    ))

    # Generate confusion matrices
    cm = confusion_matrix(
        all_labels,
        all_predictions,
        labels=list(range(len(class_names)))
    )

    cm_normalized = confusion_matrix(
        all_labels,
        all_predictions,
        labels=list(range(len(class_names))),
        normalize="true"
    )

    # Plot normalized confusion matrix
    fig, ax = plt.subplots(figsize=(16, 14))

    display = ConfusionMatrixDisplay(
        confusion_matrix=cm_normalized,
        display_labels=class_names
    )

    display.plot(
        ax=ax,
        xticks_rotation=45,
        cmap="Blues",
        colorbar=False,
        values_format=".0%"
    )

    plt.title("GeoGuessr AI - Test Confusion Matrix (Normalized)")
    plt.tight_layout()

    plt.savefig(
        DATA_DIR / "normalized_test_confusion_matrix_layer4.png",
        dpi=200
    )

    plt.close(fig)

    print("\nTest confusion matrix saved successfully.")


if __name__ == "__main__":
    main()
