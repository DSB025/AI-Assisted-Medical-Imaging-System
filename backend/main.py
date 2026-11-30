
import io
from contextlib import asynccontextmanager

from PIL import Image, UnidentifiedImageError

from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.middleware.cors import CORSMiddleware

from services.model_service import medical_model, DEVICE


# ==========================================
# CONFIGURATION
# ==========================================

MAX_FILE_SIZE = 10 * 1024 * 1024  # 10 MB

ALLOWED_FORMATS = {"JPEG", "PNG"}

MAX_IMAGE_PIXELS = 25_000_000


# ==========================================
# APPLICATION LIFESPAN
# ==========================================

@asynccontextmanager
async def lifespan(app: FastAPI):

    print("Medical Imaging API starting...")
    print("Model device:", DEVICE)

    yield

    print("Medical Imaging API shutting down...")


# ==========================================
# INITIALIZE FASTAPI
# ==========================================

app = FastAPI(
    title="AI Medical Imaging API",
    description=(
        "Educational chest X-ray classification and "
        "Grad-CAM demonstration API."
    ),
    version="1.0.0",
    lifespan=lifespan
)


# ==========================================
# CORS CONFIGURATION
# ==========================================

app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:3000",
        "http://localhost:5173"
    ],
    allow_credentials=False,
    allow_methods=["GET", "POST"],
    allow_headers=["*"]
)


# ==========================================
# IMAGE VALIDATION
# ==========================================

async def validate_image(file: UploadFile):

    if file.content_type not in [
        "image/jpeg",
        "image/png"
    ]:
        raise HTTPException(
            status_code=400,
            detail="Only JPEG and PNG images are accepted."
        )

    image_bytes = await file.read(
        MAX_FILE_SIZE + 1
    )

    if not image_bytes:
        raise HTTPException(
            status_code=400,
            detail="Uploaded file is empty."
        )

    if len(image_bytes) > MAX_FILE_SIZE:
        raise HTTPException(
            status_code=413,
            detail="Image exceeds the 10 MB limit."
        )

    try:

        with Image.open(
            io.BytesIO(image_bytes)
        ) as image:

            if image.format not in ALLOWED_FORMATS:
                raise HTTPException(
                    status_code=400,
                    detail="Unsupported image format."
                )

            if image.width * image.height > MAX_IMAGE_PIXELS:
                raise HTTPException(
                    status_code=400,
                    detail="Image dimensions are too large."
                )

            image.verify()

    except HTTPException:
        raise

    except (
        UnidentifiedImageError,
        OSError,
        Image.DecompressionBombError
    ):
        raise HTTPException(
            status_code=400,
            detail="Invalid or corrupted image."
        )

    return image_bytes


# ==========================================
# ROOT ENDPOINT
# ==========================================

@app.get("/")
def home():

    return {
        "message": "AI Medical Imaging API",
        "status": "running",
        "documentation": "/docs",
        "notice": "Educational use only. Not for clinical diagnosis."
    }


# ==========================================
# HEALTH ENDPOINT
# ==========================================

@app.get("/health")
def health():

    return {
        "status": "healthy",
        "model_loaded": medical_model.model is not None,
        "device": str(DEVICE),
        "gpu_available": DEVICE.type == "cuda"
    }


# ==========================================
# PREDICTION ENDPOINT
# ==========================================

@app.post("/predict")
async def predict_image(
    file: UploadFile = File(...)
):

    image_bytes = await validate_image(file)

    try:

        tensor, _ = medical_model.prepare_image(
            image_bytes
        )

        result = medical_model.predict(
            tensor
        )

        return {
            "status": "success",
            "filename": file.filename,
            "prediction": result,
            "notice": (
                "Educational model output only. "
                "Not a medical diagnosis."
            )
        }

    except HTTPException:
        raise

    except Exception as error:

        print("Prediction error:", error)

        raise HTTPException(
            status_code=500,
            detail="Prediction processing failed."
        )


# ==========================================
# GRAD-CAM ENDPOINT
# ==========================================

@app.post("/gradcam")
async def generate_gradcam(
    file: UploadFile = File(...)
):

    image_bytes = await validate_image(file)

    try:

        tensor, display_image = (
            medical_model.prepare_image(image_bytes)
        )

        result = medical_model.predict(
            tensor
        )

        heatmap = medical_model.generate_gradcam(
            tensor,
            display_image,
            result["predicted_class"]
        )

        return {
            "status": "success",
            "prediction": result,
            "gradcam_image": heatmap,
            "image_format": "PNG_BASE64",
            "notice": "Grad-CAM is a model explanation, not clinical evidence."
        }

    except HTTPException:
        raise

    except Exception as error:

        print("Grad-CAM error:", error)

        raise HTTPException(
            status_code=500,
            detail="Grad-CAM generation failed."
        )


# ==========================================
# COMBINED ANALYSIS ENDPOINT
# ==========================================

@app.post("/analyze")
async def analyze_image(
    file: UploadFile = File(...)
):

    image_bytes = await validate_image(file)

    try:

        tensor, display_image = (
            medical_model.prepare_image(image_bytes)
        )

        result = medical_model.predict(
            tensor
        )

        heatmap = medical_model.generate_gradcam(
            tensor,
            display_image,
            result["predicted_class"]
        )

        return {
            "status": "success",
            "filename": file.filename,
            "prediction": result,
            "gradcam_image": heatmap,
            "image_format": "PNG_BASE64",
            "notice": (
                "Educational demonstration only. "
                "Not for clinical use."
            )
        }

    except HTTPException:
        raise

    except Exception as error:

        print("Analysis error:", error)

        raise HTTPException(
            status_code=500,
            detail="Image analysis failed."
        )
