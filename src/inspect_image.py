import pandas as pd
from datasets import load_dataset
from torchvision import transforms

metadata = pd.read_csv("../data/processed/train.csv")

# Original dataset from HuggingFace
image_dataset = load_dataset("Reubencf/streetview-global", split="train")

# Get the ID of our first training image
image_id = str(metadata.loc[0, 'id'])

# Find the image in the dataset
image_index = image_dataset["id"].index(image_id)

# Retrieve the actual image
image = image_dataset[image_index]["image"]

# Define image preprocessing pipeline
transform = transforms.Compose([
    transforms.Resize(256),
    transforms.CenterCrop(224),
    transforms.ToTensor(),
    transforms.Normalize(
        mean = [0.485, 0.456, 0.406], # ImageNet mean (Used to train ResNet 18)
        std = [0.229, 0.224, 0.225] # ImageNet std (Used to train ResNet 18)
    )
])

# Apply the transformation
transformed_image = transform(image)

print("Processed shape:", transformed_image.shape)
print("Data type:", transformed_image.dtype)

# Inspect the image
print("Image dimensions:", image.size)
print("Image mode:", image.mode)

# Open the image
image.show()

