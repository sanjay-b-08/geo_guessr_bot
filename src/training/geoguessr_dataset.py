
import pandas as pd
from torch.utils.data import Dataset
from torch.utils.data import DataLoader
from datasets import load_dataset
from torchvision import transforms
from pathlib import Path

# Set project paths
PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = PROJECT_ROOT / "data" / "processed"

# Load V1 metadata
metadata = pd.read_csv(DATA_DIR / "v1_metadata.csv")

# Obtain countries list
countries = sorted(metadata["ADMIN"].unique())

# Map each country to an integer for training
class_to_index = {
    country: index for index, country in enumerate(countries)
}

# Create reverse mapping to above
index_to_class = {
    index: country for country, index in class_to_index.items()
}


class GeoGuessrDataset(Dataset):
    def __init__(self, metadata, image_dataset, class_to_index, transform=None):
        self.metadata = metadata.reset_index(drop=True)
        self.image_dataset = image_dataset
        self.class_to_index = class_to_index
        self.transform = transform
        self.image_id_to_index = {
            image_id: idx for idx, image_id in enumerate(image_dataset["id"])
        }

    def __len__(self):
        return len(self.metadata)

    def __getitem__(self, idx):
        row = self.metadata.iloc[idx]

        image_id = str(row["id"])
        image_index = self.image_id_to_index[image_id]

        image = self.image_dataset[image_index]["image"]

        label = self.class_to_index[row["ADMIN"]]

        if self.transform:
            image = self.transform(image)

        return image, label


if __name__ == "__main__":
    train_metadata = pd.read_csv(DATA_DIR / "train.csv")
    val_metadata = pd.read_csv(DATA_DIR / "validation.csv")
    test_metadata = pd.read_csv(DATA_DIR / "test.csv")

    image_dataset = load_dataset(
        "Reubencf/streetview-global",
        split="train"
    )

    transform = transforms.Compose([
        transforms.Resize(256),
        transforms.CenterCrop(224),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=[0.485, 0.456, 0.406],  # ImageNet mean (Used to train ResNet18)
            std=[0.229, 0.224, 0.225]  # ImageNet std (Used to train ResNet18)
        )
    ])

    train_dataset = GeoGuessrDataset(
        train_metadata,
        image_dataset,
        class_to_index,
        transform
    )

    val_dataset = GeoGuessrDataset(
        val_metadata,
        image_dataset,
        class_to_index,
        transform
    )

    test_dataset = GeoGuessrDataset(
        test_metadata,
        image_dataset,
        class_to_index,
        transform
    )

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

    test_loader = DataLoader(
        test_dataset,
        batch_size=32,
        shuffle=False,
        num_workers=0
    )

    print("Training batches:", len(train_loader))
    print("Validation batches:", len(val_loader))
    print("Testing batches:", len(test_loader))

    images, labels = next(iter(train_loader))
    val_images, val_labels = next(iter(val_loader))
    test_images, test_labels = next(iter(test_loader))

    print("Training batch:", images.shape)
    print("Validation batch:", val_images.shape)
    print("Testing batch:", test_images.shape)
