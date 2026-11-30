
import os
import cv2
import torch
import numpy as np
import matplotlib.pyplot as plt

from PIL import Image
from torchvision import transforms
from torchvision.models import densenet121

from medmnist import PneumoniaMNIST

from pytorch_grad_cam import GradCAM
from pytorch_grad_cam.utils.model_targets import ClassifierOutputTarget
from pytorch_grad_cam.utils.image import show_cam_on_image


# ==========================================
# CONFIGURATION
# ==========================================

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

DATA_DIR = "./data/raw/MedMNIST"
MODEL_PATH = "./models/best_model.pth"

OUTPUT_DIR = "./experiments/gradcam"

os.makedirs(OUTPUT_DIR, exist_ok=True)

CLASS_NAMES = ["Normal", "Pneumonia"]

print("Device:", DEVICE)


# ==========================================
# LOAD TRAINED MODEL
# ==========================================

model = densenet121(weights=None)

model.classifier = torch.nn.Linear(
    model.classifier.in_features,
    2
)

checkpoint = torch.load(
    MODEL_PATH,
    map_location=DEVICE,
    weights_only=True
)

model.load_state_dict(
    checkpoint["model_state_dict"]
)

model = model.to(DEVICE)
model.eval()

print("Trained DenseNet121 loaded successfully.")


# ==========================================
# LOAD TEST DATASET
# ==========================================

transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.Grayscale(num_output_channels=3),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])

test_dataset = PneumoniaMNIST(
    root=DATA_DIR,
    split="test",
    size=224,
    download=False,
    transform=transform
)


# ==========================================
# SELECT TEST IMAGE
# ==========================================

IMAGE_INDEX = 0

image_tensor, actual_label = test_dataset[IMAGE_INDEX]

actual_label = int(np.asarray(actual_label).item())

# Recover original RGB image for visualization

raw_image = test_dataset.imgs[IMAGE_INDEX]

if raw_image.ndim == 2:
    raw_image = np.stack(
        [raw_image] * 3,
        axis=-1
    )

elif raw_image.shape[-1] == 1:
    raw_image = np.repeat(
        raw_image,
        3,
        axis=-1
    )

original_image = cv2.resize(
    raw_image.astype(np.uint8),
    (224, 224)
)

rgb_image = original_image.astype(
    np.float32
) / 255.0

input_tensor = image_tensor.unsqueeze(0).to(DEVICE)


# ==========================================
# GENERATE PREDICTION
# ==========================================

with torch.no_grad():

    output = model(input_tensor)

    probabilities = torch.softmax(
        output.float(),
        dim=1
    )

    predicted_class = int(
        output.argmax(dim=1).item()
    )

    confidence = float(
        probabilities[0, predicted_class].item()
    )

print("\nPREDICTION RESULTS")
print("-" * 40)

print("Actual:", CLASS_NAMES[actual_label])
print("Predicted:", CLASS_NAMES[predicted_class])
print("Confidence:", round(confidence * 100, 2), "%")


# ==========================================
# GENERATE GRAD-CAM
# ==========================================

target_layers = [
    model.features.denseblock4
]

targets = [
    ClassifierOutputTarget(predicted_class)
]

with GradCAM(
    model=model,
    target_layers=target_layers
) as cam:

    grayscale_cam = cam(
        input_tensor=input_tensor,
        targets=targets
    )[0]


# ==========================================
# CREATE HEATMAP OVERLAY
# ==========================================

visualization = show_cam_on_image(
    rgb_image,
    grayscale_cam,
    use_rgb=True
)


# ==========================================
# SAVE RESULTS
# ==========================================

output_path = os.path.join(
    OUTPUT_DIR,
    "gradcam_result.png"
)

fig, axes = plt.subplots(
    1, 3,
    figsize=(15, 5)
)

axes[0].imshow(rgb_image)
axes[0].set_title("Original X-ray")

axes[1].imshow(
    grayscale_cam,
    cmap="jet"
)
axes[1].set_title("Grad-CAM Heatmap")

axes[2].imshow(visualization)
axes[2].set_title("Grad-CAM Overlay")

for ax in axes:
    ax.axis("off")

fig.suptitle(
    f"Predicted: {CLASS_NAMES[predicted_class]} | "
    f"Confidence: {confidence * 100:.2f}%"
)

plt.tight_layout()

plt.savefig(
    output_path,
    dpi=150,
    bbox_inches="tight"
)

plt.show()

print("\nGrad-CAM generated successfully!")
print("Saved at:", output_path)
