
import base64
import io
import os

import cv2
import numpy as np
import torch
import torch.nn as nn

from PIL import Image, ImageOps
from torchvision import transforms
from torchvision.models import densenet121

from pytorch_grad_cam import GradCAM
from pytorch_grad_cam.utils.model_targets import ClassifierOutputTarget
from pytorch_grad_cam.utils.image import show_cam_on_image


# ==========================================
# CONFIGURATION
# ==========================================

BASE_DIR = os.path.dirname(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
)

MODEL_PATH = os.path.join(
    BASE_DIR, "models", "best_model.pth"
)

CLASS_NAMES = ["Normal", "Pneumonia"]

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

IMAGE_SIZE = 224

MEAN = [0.485, 0.456, 0.406]
STD = [0.229, 0.224, 0.225]


# ==========================================
# PREPROCESSING
# ==========================================

image_transform = transforms.Compose([
    transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
    transforms.Grayscale(num_output_channels=3),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=MEAN,
        std=STD
    )
])


# ==========================================
# MODEL SERVICE
# ==========================================

class MedicalImagingModel:

    def __init__(self):

        self.model = None
        self.load_model()

    def load_model(self):

        if not os.path.exists(MODEL_PATH):
            raise FileNotFoundError(
                f"Model checkpoint not found: {MODEL_PATH}"
            )

        print("Loading DenseNet121...")

        self.model = densenet121(weights=None)

        self.model.classifier = nn.Linear(
            self.model.classifier.in_features,
            2
        )

        checkpoint = torch.load(
            MODEL_PATH,
            map_location=DEVICE,
            weights_only=True
        )

        self.model.load_state_dict(
            checkpoint["model_state_dict"]
        )

        self.model = self.model.to(DEVICE)
        self.model.eval()

        print("Model loaded successfully.")
        print("Execution device:", DEVICE)

    def prepare_image(self, image_bytes):

        image = Image.open(
            io.BytesIO(image_bytes)
        )

        image = ImageOps.exif_transpose(image)
        image = image.convert("L")

        display_image = image.resize(
            (IMAGE_SIZE, IMAGE_SIZE)
        ).convert("RGB")

        tensor = image_transform(
            image
        ).unsqueeze(0)

        return tensor.to(DEVICE), display_image

    def predict(self, tensor):

        self.model.eval()

        with torch.inference_mode():

            output = self.model(tensor)

            probabilities = torch.softmax(
                output.float(),
                dim=1
            )[0]

            predicted_class = int(
                torch.argmax(probabilities).item()
            )

        return {
            "predicted_class": predicted_class,
            "predicted_label": CLASS_NAMES[predicted_class],
            "confidence": float(
                probabilities[predicted_class].item()
            ),
            "probabilities": {
                CLASS_NAMES[i]: float(probabilities[i].item())
                for i in range(2)
            }
        }

    def generate_gradcam(self, tensor, display_image, target_class):

        target_layers = [
            self.model.features.denseblock4
        ]

        targets = [
            ClassifierOutputTarget(target_class)
        ]

        with GradCAM(
            model=self.model,
            target_layers=target_layers
        ) as cam:

            grayscale_cam = cam(
                input_tensor=tensor,
                targets=targets
            )[0]

        rgb_image = (
            np.asarray(display_image).astype(np.float32) / 255.0
        )

        overlay = show_cam_on_image(
            rgb_image,
            grayscale_cam,
            use_rgb=True
        )

        success, encoded_image = cv2.imencode(
            ".png",
            cv2.cvtColor(
                overlay,
                cv2.COLOR_RGB2BGR
            )
        )

        if not success:
            raise RuntimeError("Could not encode Grad-CAM image")

        image_base64 = base64.b64encode(
            encoded_image.tobytes()
        ).decode("utf-8")

        return image_base64


# ==========================================
# INITIALIZE MODEL
# ==========================================

medical_model = MedicalImagingModel()
