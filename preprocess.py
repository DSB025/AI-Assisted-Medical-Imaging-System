
import os
import numpy as np
import torch
import matplotlib.pyplot as plt

from torch.utils.data import DataLoader
from torchvision import transforms
from medmnist import PneumoniaMNIST


# ==========================================
# CONFIGURATION
# ==========================================

DATA_DIR = "./data/raw/MedMNIST"
IMAGE_SIZE = 224
BATCH_SIZE = 8

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

print("Using device:", DEVICE)


# ==========================================
# IMAGE TRANSFORMATIONS
# ==========================================

train_transform = transforms.Compose([
    transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
    transforms.Grayscale(num_output_channels=3),
    transforms.RandomRotation(5),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])

eval_transform = transforms.Compose([
    transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
    transforms.Grayscale(num_output_channels=3),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])


# ==========================================
# LOAD DATASETS
# ==========================================

train_dataset = PneumoniaMNIST(
    root=DATA_DIR,
    split="train",
    size=224,
    download=False,
    transform=train_transform
)

val_dataset = PneumoniaMNIST(
    root=DATA_DIR,
    split="val",
    size=224,
    download=False,
    transform=eval_transform
)

test_dataset = PneumoniaMNIST(
    root=DATA_DIR,
    split="test",
    size=224,
    download=False,
    transform=eval_transform
)


# ==========================================
# CREATE DATALOADERS
# ==========================================

train_loader = DataLoader(
    train_dataset,
    batch_size=BATCH_SIZE,
    shuffle=True,
    num_workers=0,
    pin_memory=torch.cuda.is_available()
)

val_loader = DataLoader(
    val_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=0,
    pin_memory=torch.cuda.is_available()
)

test_loader = DataLoader(
    test_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=0,
    pin_memory=torch.cuda.is_available()
)


# ==========================================
# DATASET INFORMATION
# ==========================================

print("\nDATASET INFORMATION")
print("-" * 40)

print("Training:", len(train_dataset))
print("Validation:", len(val_dataset))
print("Testing:", len(test_dataset))

labels = np.asarray(train_dataset.labels).reshape(-1)

print("\nTraining class distribution:")

unique, counts = np.unique(labels, return_counts=True)

for label, count in zip(unique, counts):
    name = "Normal" if int(label) == 0 else "Pneumonia"
    print(f"{name}: {count}")


# ==========================================
# TEST A BATCH
# ==========================================

images, labels = next(iter(train_loader))

print("\nBATCH VERIFICATION")
print("-" * 40)

print("Image shape:", images.shape)
print("Label shape:", labels.shape)
print("Image dtype:", images.dtype)
print("Image device before transfer:", images.device)

images = images.to(DEVICE)

print("Image device after transfer:", images.device)

assert images.shape[1:] == (3, 224, 224)

print("\nPREPROCESSING COMPLETED SUCCESSFULLY!")
