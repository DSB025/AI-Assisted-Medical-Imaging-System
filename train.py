
import os
import json
import numpy as np
import torch
import torch.nn as nn

from torch.utils.data import DataLoader
from torchvision import transforms
from torchvision.models import densenet121, DenseNet121_Weights
from medmnist import PneumoniaMNIST

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix
)

from tqdm import tqdm


# ==========================================
# 1. CONFIGURATION
# ==========================================

DATA_DIR = "./data/raw/MedMNIST"
MODEL_DIR = "./models"

os.makedirs(MODEL_DIR, exist_ok=True)

BATCH_SIZE = 4
EPOCHS = 5
IMAGE_SIZE = 224

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

USE_AMP = DEVICE.type == "cuda"

print("=" * 55)
print("DENSENET121 MEDICAL IMAGE CLASSIFICATION")
print("=" * 55)

print("Device:", DEVICE)

if USE_AMP:
    print("GPU:", torch.cuda.get_device_name(0))
    print("Mixed precision: Enabled")


# ==========================================
# 2. IMAGE TRANSFORMATIONS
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
# 3. LOAD DATASETS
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
# 4. CREATE DATALOADERS
# ==========================================

train_loader = DataLoader(
    train_dataset,
    batch_size=BATCH_SIZE,
    shuffle=True,
    num_workers=0,
    pin_memory=USE_AMP
)

val_loader = DataLoader(
    val_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=0,
    pin_memory=USE_AMP
)

test_loader = DataLoader(
    test_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=0,
    pin_memory=USE_AMP
)

print("\nDataset loaded successfully.")


# ==========================================
# 5. HANDLE CLASS IMBALANCE
# ==========================================

labels = np.asarray(
    train_dataset.labels
).reshape(-1).astype(int)

class_counts = np.bincount(labels, minlength=2)

class_weights = len(labels) / (
    2.0 * np.maximum(class_counts, 1)
)

print("\nClass distribution:")
print("Normal:", class_counts[0])
print("Pneumonia:", class_counts[1])

print("Class weights:", class_weights)


# ==========================================
# 6. LOAD PRETRAINED DENSENET121
# ==========================================

print("\nLoading pretrained DenseNet121...")

weights = DenseNet121_Weights.DEFAULT

model = densenet121(weights=weights)

# Freeze all original parameters

for param in model.parameters():
    param.requires_grad = False

# Unfreeze final feature block

for param in model.features.denseblock4.parameters():
    param.requires_grad = True

for param in model.features.norm5.parameters():
    param.requires_grad = True

# Replace final classification layer

in_features = model.classifier.in_features

model.classifier = nn.Linear(
    in_features,
    2
)

model = model.to(DEVICE)

print("DenseNet121 loaded successfully.")
print("Output classes: 2")


# ==========================================
# 7. LOSS FUNCTION AND OPTIMIZER
# ==========================================

weights_tensor = torch.tensor(
    class_weights,
    dtype=torch.float32,
    device=DEVICE
)

criterion = nn.CrossEntropyLoss(
    weight=weights_tensor
)

optimizer = torch.optim.Adam([
    {
        "params": model.features.denseblock4.parameters(),
        "lr": 0.00001
    },
    {
        "params": model.features.norm5.parameters(),
        "lr": 0.00001
    },
    {
        "params": model.classifier.parameters(),
        "lr": 0.001
    }
])

scaler = torch.amp.GradScaler(
    "cuda",
    enabled=USE_AMP
)


# ==========================================
# 8. EVALUATION FUNCTION
# ==========================================

def evaluate(loader):

    model.eval()

    total_loss = 0.0
    all_labels = []
    all_predictions = []
    all_probabilities = []

    with torch.no_grad():

        for images, labels in loader:

            images = images.to(
                DEVICE,
                non_blocking=True
            )

            labels = labels.reshape(-1).long().to(DEVICE)

            with torch.amp.autocast(
                device_type=DEVICE.type,
                enabled=USE_AMP
            ):

                outputs = model(images)

                loss = criterion(outputs, labels)

            probabilities = torch.softmax(
                outputs.float(),
                dim=1
            )

            predictions = outputs.argmax(dim=1)

            total_loss += loss.item() * images.size(0)

            all_labels.extend(labels.cpu().numpy())

            all_predictions.extend(
                predictions.cpu().numpy()
            )

            all_probabilities.extend(
                probabilities[:, 1].cpu().numpy()
            )

    avg_loss = total_loss / len(loader.dataset)

    accuracy = accuracy_score(
        all_labels,
        all_predictions
    )

    precision = precision_score(
        all_labels,
        all_predictions,
        zero_division=0
    )

    recall = recall_score(
        all_labels,
        all_predictions,
        zero_division=0
    )

    f1 = f1_score(
        all_labels,
        all_predictions,
        zero_division=0
    )

    auc = roc_auc_score(
        all_labels,
        all_probabilities
    )

    cm = confusion_matrix(
        all_labels,
        all_predictions,
        labels=[0, 1]
    )

    return {
        "loss": avg_loss,
        "accuracy": accuracy,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "auc": auc,
        "confusion_matrix": cm.tolist()
    }


# ==========================================
# 9. TRAINING LOOP
# ==========================================

best_val_loss = float("inf")

history = []

for epoch in range(EPOCHS):

    model.train()

    # Keep frozen feature blocks in evaluation mode
    model.features.eval()

    model.features.denseblock4.train()
    model.features.norm5.train()
    model.classifier.train()

    running_loss = 0.0

    progress = tqdm(
        train_loader,
        desc=f"Epoch {epoch + 1}/{EPOCHS}"
    )

    for images, labels in progress:

        images = images.to(
            DEVICE,
            non_blocking=True
        )

        labels = labels.reshape(-1).long().to(DEVICE)

        optimizer.zero_grad(set_to_none=True)

        with torch.amp.autocast(
            device_type=DEVICE.type,
            enabled=USE_AMP
        ):

            outputs = model(images)

            loss = criterion(outputs, labels)

        scaler.scale(loss).backward()

        scaler.step(optimizer)

        scaler.update()

        running_loss += loss.item() * images.size(0)

        progress.set_postfix(
            loss=f"{loss.item():.4f}"
        )

    train_loss = running_loss / len(train_dataset)

    val_metrics = evaluate(val_loader)

    print("\n" + "=" * 45)
    print(f"EPOCH {epoch + 1}/{EPOCHS}")
    print("=" * 45)

    print(f"Training Loss: {train_loss:.4f}")
    print(f"Validation Loss: {val_metrics['loss']:.4f}")
    print(f"Validation Accuracy: {val_metrics['accuracy']:.4f}")
    print(f"Validation Precision: {val_metrics['precision']:.4f}")
    print(f"Validation Recall: {val_metrics['recall']:.4f}")
    print(f"Validation F1: {val_metrics['f1']:.4f}")
    print(f"Validation AUC: {val_metrics['auc']:.4f}")

    history.append({
        "epoch": epoch + 1,
        "train_loss": train_loss,
        "val_loss": val_metrics["loss"],
        "val_accuracy": val_metrics["accuracy"],
        "val_f1": val_metrics["f1"],
        "val_auc": val_metrics["auc"]
    })

    # Save latest checkpoint after every epoch

    torch.save(
        {
            "epoch": epoch + 1,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "val_loss": val_metrics["loss"]
        },
        os.path.join(MODEL_DIR, "last_model.pth")
    )

    # Save best model

    if val_metrics["loss"] < best_val_loss:

        best_val_loss = val_metrics["loss"]

        torch.save(
            {
                "epoch": epoch + 1,
                "model_state_dict": model.state_dict(),
                "val_loss": best_val_loss,
                "classes": {
                    0: "Normal",
                    1: "Pneumonia"
                }
            },
            os.path.join(MODEL_DIR, "best_model.pth")
        )

        print("Best model checkpoint saved!")


# ==========================================
# 10. SAVE TRAINING HISTORY
# ==========================================

with open(
    os.path.join(MODEL_DIR, "training_history.json"),
    "w"
) as file:

    json.dump(history, file, indent=4)


# ==========================================
# 11. TEST BEST MODEL
# ==========================================

print("\nLoading best model for final testing...")

checkpoint = torch.load(
    os.path.join(MODEL_DIR, "best_model.pth"),
    map_location=DEVICE,
    weights_only=True
)

model.load_state_dict(
    checkpoint["model_state_dict"]
)

test_metrics = evaluate(test_loader)

print("\n" + "=" * 55)
print("FINAL TEST RESULTS")
print("=" * 55)

for key, value in test_metrics.items():

    print(f"{key}: {value}")

with open(
    os.path.join(MODEL_DIR, "test_metrics.json"),
    "w"
) as file:

    json.dump(test_metrics, file, indent=4)

print("\nMODEL TRAINING COMPLETED!")
print("Saved model:", os.path.join(MODEL_DIR, "best_model.pth"))
print("Training history:", os.path.join(MODEL_DIR, "training_history.json"))
print("Test results:", os.path.join(MODEL_DIR, "test_metrics.json"))
