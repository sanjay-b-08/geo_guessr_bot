
import torch
import torch.nn as nn
from torchvision import models, transforms
from PIL import Image
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]

MODEL_PATH = PROJECT_ROOT / "models" / "best_model_letterbox_layer4.pth"
SAMPLE_IMAGE_PATH = PROJECT_ROOT / "sample_images" / "india.png"


# Load the pretrained ResNet18 architecture
weights = models.ResNet18_Weights.DEFAULT
model = models.resnet18(weights=weights)

# Replace the final layer with our 25-country classifier
model.fc = nn.Linear(512, 25)

# Load our letterbox-trained weights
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


def letterbox(image, size=224):
    image = image.convert("RGB")
    image.thumbnail((size, size), Image.Resampling.BILINEAR)

    background = Image.new("RGB", (size, size), (0, 0, 0))

    x = (size - image.width) // 2
    y = (size - image.height) // 2

    background.paste(image, (x, y))

    return background


letterbox_transform = transforms.Compose([
    transforms.Lambda(letterbox),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])


def predict_image(image_path, image_transform=letterbox_transform):
    image = Image.open(image_path).convert("RGB")

    # Save the actual image being passed to the model
    debug_image = letterbox(image.copy())
    debug_image.save(
        PROJECT_ROOT / "sample_images" / "live_model_input.png"
    )

    image = image_transform(image)
    image = image.unsqueeze(0)

    with torch.no_grad():
        outputs = model(image)
        probabilities = torch.softmax(outputs, dim=1)

    top_probabilities, top_indices = torch.topk(
        probabilities, 5, dim=1
    )

    predictions = []

    for probability, index in zip(top_probabilities[0], top_indices[0]):
        country = idx_to_class[index.item()]
        confidence = probability.item() * 100

        predictions.append((country, confidence))

    return predictions


if __name__ == "__main__":
    image_path = PROJECT_ROOT / "sample_images" / "test.png"

    predictions = predict_image(image_path)

    print("\nLetterbox preprocessing:")

    for country, confidence in predictions:
        print(f"{country}: {confidence:.2f}%")
