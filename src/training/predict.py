import torch
import torch.nn as nn
from torchvision import models, transforms
from PIL import Image
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]

MODEL_PATH = PROJECT_ROOT / "models" / "best_model_finetuned.pth"
SAMPLE_IMAGE_PATH = PROJECT_ROOT / "sample_images" / "india.png"


# Load the pretrained ResNet18 architecture
weights = models.ResNet18_Weights.DEFAULT
model = models.resnet18(weights=weights)

# Replace the final layer with our 25-country classifier
model.fc = nn.Linear(512, 25)

# Load our fine-tuned weights
checkpoint = torch.load(
    MODEL_PATH,
    map_location="cpu",
    weights_only=True
)

model.load_state_dict(checkpoint["model_state_dict"])

# Set model to evaluation mode
model.eval()

# Recover the country-label mapping
class_to_index = checkpoint["class_to_index"]
idx_to_class = {index: country for country, index in class_to_index.items()}

transform = transforms.Compose([
    transforms.Resize(256),
    transforms.CenterCrop(224),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])

def predict_image(image_path):
    image = Image.open(image_path).convert("RGB")

    image = transform(image)
    image = image.unsqueeze(0)

    with torch.no_grad():
        outputs = model(image)
        probabilities = torch.softmax(outputs, dim=1)

    top_probabilities, top_indices = torch.topk(probabilities, 5, dim=1)

    predictions = []

    for probability, index in zip(top_probabilities[0], top_indices[0]):
        country = idx_to_class[index.item()]
        confidence = probability.item() * 100

        predictions.append((country, confidence))

    return predictions

if __name__ == "__main__":
    image_path = SAMPLE_IMAGE_PATH

    predictions = predict_image(image_path)

    print("Top 5 predictions:")

    for country, confidence in predictions:
        print(f"{country}: {confidence:.2f}%")