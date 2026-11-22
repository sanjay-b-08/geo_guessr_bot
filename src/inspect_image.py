import pandas as pd
from datasets import load_dataset

metadata = pd.read_csv("../data/processed/train.csv")

# Original dataset from HuggingFace
image_dataset = load_dataset("Reubencf/streetview-global", split="train")

# Get the ID of our first training image
image_id = str(metadata.loc[0, 'id'])

# Find the image in the dataset
image_index = image_dataset["id"].index(image_id)

# Retrieve the actual image
image = image_dataset[image_index]["image"]

# Inspect the image
print("Image dimensions:", image.size)
print("Image mode:", image.mode)

# Open the image
image.show()

