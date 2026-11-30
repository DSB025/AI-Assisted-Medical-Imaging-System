
import os
import medmnist

from medmnist import PneumoniaMNIST

# Project dataset directory
DATA_DIR = "./data/raw/MedMNIST"

os.makedirs(DATA_DIR, exist_ok=True)

print("=" * 50)
print("PNEUMONIAMNIST DATASET DOWNLOAD")
print("=" * 50)

# Download 224x224 version
train_dataset = PneumoniaMNIST(
    split="train",
    root=DATA_DIR,
    download=True,
    size=224
)

val_dataset = PneumoniaMNIST(
    split="val",
    root=DATA_DIR,
    download=True,
    size=224
)

test_dataset = PneumoniaMNIST(
    split="test",
    root=DATA_DIR,
    download=True,
    size=224
)

print("\nDATASET DOWNLOAD COMPLETED")

print("Training images:", len(train_dataset))
print("Validation images:", len(val_dataset))
print("Testing images:", len(test_dataset))

print("\nClasses:")
print(train_dataset.info["label"])

print("\nDATASET READY!")
