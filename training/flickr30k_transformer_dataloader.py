
import sys
from pathlib import Path
import json

import torch
from torch.utils.data import Dataset, DataLoader
from torch.nn.utils.rnn import pad_sequence

from PIL import Image
from torchvision import transforms

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from config import (
    DATASET_DIR,
    TRAIN_JSON,
    DEV_JSON,
    TEST_JSON,
    VOCAB_PATH,
    IMAGE_SIZE,
    BATCH_SIZE,
    MAX_LENGTH,
    DEVICE
)


# ---------------------------------------
# IMAGE TRANSFORMATIONS
# ---------------------------------------

image_transform = transforms.Compose([
    transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])


# ---------------------------------------
# FLICKR30K DATASET
# ---------------------------------------

class Flickr30kDataset(Dataset):

    def __init__(self, annotation_file, transform=None):

        self.transform = transform

        with open(annotation_file, "r", encoding="utf-8") as f:
            self.records = json.load(f)

        with open(VOCAB_PATH, "r", encoding="utf-8") as f:
            vocabulary = json.load(f)

        self.word_to_index = vocabulary["word_to_index"]

        self.pad_idx = self.word_to_index["<pad>"]
        self.end_idx = self.word_to_index["endseq"]

        print(
            f"Loaded {len(self.records)} caption records "
            f"from {Path(annotation_file).name}"
        )

    def __len__(self):
        return len(self.records)

    def __getitem__(self, index):

        record = self.records[index]

        # Load image
        image_path = DATASET_DIR / "images" / record["image"]

        image = Image.open(image_path).convert("RGB")

        if self.transform:
            image = self.transform(image)

        # Get caption token IDs
        tokens = record["tokens"]

        # Limit caption length while preserving end token
        if len(tokens) > MAX_LENGTH:
            tokens = tokens[:MAX_LENGTH]
            tokens[-1] = self.end_idx

        caption = torch.tensor(
            tokens,
            dtype=torch.long
        )

        return image, caption


# ---------------------------------------
# COLLATE FUNCTION
# ---------------------------------------

def collate_fn(batch):

    images, captions = zip(*batch)

    images = torch.stack(images, dim=0)

    captions = pad_sequence(
        captions,
        batch_first=True,
        padding_value=0
    )

    return images, captions


# ---------------------------------------
# CREATE DATALOADERS
# ---------------------------------------

def get_dataloaders():

    train_dataset = Flickr30kDataset(
        TRAIN_JSON,
        transform=image_transform
    )

    dev_dataset = Flickr30kDataset(
        DEV_JSON,
        transform=image_transform
    )

    test_dataset = Flickr30kDataset(
        TEST_JSON,
        transform=image_transform
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=0,
        pin_memory=(DEVICE.type == "cuda"),
        collate_fn=collate_fn
    )

    dev_loader = DataLoader(
        dev_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=0,
        pin_memory=(DEVICE.type == "cuda"),
        collate_fn=collate_fn
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=0,
        pin_memory=(DEVICE.type == "cuda"),
        collate_fn=collate_fn
    )

    return train_loader, dev_loader, test_loader


# ---------------------------------------
# TEST DATALOADER
# ---------------------------------------

if __name__ == "__main__":

    train_loader, dev_loader, test_loader = get_dataloaders()

    images, captions = next(iter(train_loader))

    print("\n--- DATALOADER TEST ---")
    print("Device:", DEVICE)

    print("Image batch shape:", images.shape)
    print("Caption batch shape:", captions.shape)

    print("First caption token IDs:")
    print(captions[0].tolist())

    print("\nDataset sizes:")
    print("Training records:", len(train_loader.dataset))
    print("Validation records:", len(dev_loader.dataset))
    print("Testing records:", len(test_loader.dataset))

    print("\nNumber of batches:")
    print("Training:", len(train_loader))
    print("Validation:", len(dev_loader))
    print("Testing:", len(test_loader))
