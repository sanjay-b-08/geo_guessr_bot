import torch
import torch.nn as nn
from torchvision import models, transforms
import pandas as pd
from datasets import load_dataset
from torch.utils.data import DataLoader
from sklearn.metrics import confusion_matrix, classification_report, ConfusionMatrixDisplay
from geoguessr_dataset import GeoGuessrDataset, class_to_index
import matplotlib.pyplot as plt
from collections import Counter

weights = models.ResNet18_Weights.DEFAULT
model = models.resnet18(weights = weights)

# Replace the original 1,000-class layer with our 25-class layer
model.fc = nn.Linear(512, 25)

# Load our trained checkpoint
checkpoint = torch.load(
    "../models/best_model_finetuned.pth",
    weights_only=True
)

model.load_state_dict(checkpoint["model_state_dict"])

# Switch to evaluation mode
model.eval()

# Get the country mapping
class_to_index = checkpoint["class_to_index"]

idx_to_class = {
    index: country
    for country, index in class_to_index.items()
}

def main():
    # Load validation metadata
    val_metadata = pd.read_csv(
        "../data/processed/validation.csv"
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

    # Create validation dataset
    val_dataset = GeoGuessrDataset(
        val_metadata,
        image_dataset,
        class_to_index,
        transform
    )

    # Create DataLoader
    val_loader = DataLoader(
        val_dataset,
        batch_size=32,
        shuffle=False,
        num_workers=0
    )

    feature_extractor = nn.Sequential(*list(model.children())[:-1])
    feature_extractor.eval()

    all_predictions = []
    all_labels = []

    with torch.no_grad():
        for images, labels in val_loader:
            features = feature_extractor(images)
            features = torch.flatten(features, start_dim=1)

            outputs = model.fc(features)
            predictions = outputs.argmax(dim=1)

            all_predictions.extend(predictions.tolist())
            all_labels.extend(labels.tolist())


    class_names = [
        idx_to_class[i]
        for i in range(len(idx_to_class))
    ]

        # Find specific prediction patterns
    canada_to_us = [
        i for i, (actual, predicted) in enumerate(
            zip(all_labels, all_predictions)
        )
        if idx_to_class[actual] == "Canada"
        and idx_to_class[predicted] == "United States of America"
    ]

    south_africa_to_brazil = [
        i for i, (actual, predicted) in enumerate(
            zip(all_labels, all_predictions)
        )
        if idx_to_class[actual] == "South Africa"
        and idx_to_class[predicted] == "Brazil"
    ]

    correct_canada = [
        i for i, (actual, predicted) in enumerate(
            zip(all_labels, all_predictions)
        )
        if idx_to_class[actual] == "Canada"
        and actual == predicted
    ]

    print("\nError Analysis:")
    print(f"Canada predicted as US: {len(canada_to_us)}")
    print(f"South Africa predicted as Brazil: {len(south_africa_to_brazil)}")
    print(f"Correctly predicted Canada: {len(correct_canada)}")

    # Display misclassified Canadian images
    fig, axes = plt.subplots(2, 5, figsize=(15, 7))

    for ax, index in zip(axes.flat, correct_canada[:10]):
        image, label = val_dataset[index]

        # Reverse image normalization for display
        mean = torch.tensor([0.485, 0.456, 0.406])
        std = torch.tensor([0.229, 0.224, 0.225])

        image = image * std[:, None, None] + mean[:, None, None]
        image = image.permute(1, 2, 0).numpy().clip(0, 1)

        ax.imshow(image)
        ax.set_title(
            "Correctly Classified Canadian Images: "
        )
        ax.axis("off")

    """ plt.suptitle("Canadian Images Correctly Classified")
    plt.tight_layout()
    plt.show() """

        # Compare Canadian image sequences
    misclassified_sequences = [
        val_dataset.metadata.iloc[i]["sequence"]
        for i in canada_to_us
    ]

    correct_sequences = [
        val_dataset.metadata.iloc[i]["sequence"]
        for i in correct_canada
    ]

    # Get the six misclassified images from the largest sequence
    target_sequence = "cm9t0t2ds45i16lcqu3y49"

    sequence_indices = [
        i for i in canada_to_us
        if val_dataset.metadata.iloc[i]["sequence"] == target_sequence
    ]

    fig, axes = plt.subplots(2, 3, figsize=(15, 9))

    mean = torch.tensor([0.485, 0.456, 0.406])
    std = torch.tensor([0.229, 0.224, 0.225])

    for ax, index in zip(axes.flat, sequence_indices):
        image, label = val_dataset[index]

        with torch.no_grad():
            features = feature_extractor(image.unsqueeze(0))
            features = torch.flatten(features, start_dim=1)

            outputs = model.fc(features)
            probabilities = torch.softmax(outputs, dim=1)

            top_probabilities, top_indices = probabilities.topk(5, dim=1)

        # Reverse normalization for visualization
        display_image = image * std[:, None, None] + mean[:, None, None]
        display_image = display_image.permute(1, 2, 0).numpy().clip(0, 1)

        top_predictions = "\n".join(
            f"{idx_to_class[index.item()]}: {score.item():.1%}"
            for score, index in zip(
                top_probabilities[0],
                top_indices[0]
            )
        )

        ax.imshow(display_image)
        ax.set_title(
            f"Actual: Canada\nTop 5 Predictions:\n{top_predictions}",
            fontsize=9
        )
        ax.axis("off")

    plt.suptitle("Canadian Misclassifications - Sequence Analysis")
    plt.tight_layout()
    #plt.show()

    print(f"\nImages from selected sequence: {len(sequence_indices)}")

    """ print("\nMisclassified Canadian Sequences:")
    print(Counter(misclassified_sequences))

    print("\nCorrectly Classified Canadian Sequences:")
    print(Counter(correct_sequences)) """

    print("\nClassification Report:")
    print(classification_report(
        all_labels,
        all_predictions,
        labels=list(range(len(class_names))),
        target_names=class_names,
        zero_division=0
    ))

    cm = confusion_matrix(
        all_labels,
        all_predictions,
        labels=list(range(len(class_names)))
    )

    cm_normalized = confusion_matrix(
        all_labels,
        all_predictions,
        labels=list(range(len(class_names))),
        normalize='true'
    )
    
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

    plt.title("GeoGuessr AI - Validation Confusion Matrix (Normalized)")
    plt.tight_layout()

    plt.savefig(
        "../data/processed/normalized_validation_confusion_matrix.png",
        dpi=200
    )

    #plt.show()

if __name__ == "__main__":
    main()