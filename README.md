# MedVision AI – AI-Assisted Medical Imaging and Diagnosis System

An AI-powered chest X-ray image classification prototype that uses **DenseNet121**, **PyTorch**, **FastAPI**, **React**, and **Grad-CAM** to classify chest X-ray images into two categories: Normal and Pneumonia.

> **Disclaimer:** This project is developed for educational and research purposes only. It is not a clinically validated medical device and must not be used for diagnosis or treatment decisions.

## 1. Project Overview

MedVision AI provides a web-based interface for uploading chest X-ray images and receiving an AI-generated classification.

The system also generates a Grad-CAM visualization to help illustrate which image regions influenced the model's prediction.

### Main objectives

- Develop a deep learning model for chest X-ray classification.
- Apply transfer learning using DenseNet121.
- Build an API for image analysis using FastAPI.
- Develop a responsive React frontend.
- Generate visual explanations using Grad-CAM.
- Display prediction scores and analysis results.

## 2. Key Features

- Chest X-ray upload supporting PNG and JPEG.
- Image preprocessing and normalization.
- Deep learning-based classification.
- Normal and Pneumonia class probability scores.
- Grad-CAM visualization.
- React-based interactive dashboard.
- FastAPI backend integration.
- Session-based analysis history.
- Responsive user interface.

## 3. Technology Stack

| Component | Technology |
|---|---|
| Programming language | Python |
| Deep learning framework | PyTorch |
| Model architecture | DenseNet121 |
| Image processing | OpenCV, Pillow |
| Dataset | PneumoniaMNIST |
| Explainable AI | Grad-CAM |
| Backend | FastAPI |
| Frontend | React |
| Frontend tooling | Vite |
| Icons | Lucide React |
| API server | Uvicorn |
| Version control | Git and GitHub |

## 4. System Architecture

```text
                 USER
                  |
                  v
          REACT FRONTEND
                  |
          Upload Chest X-ray
                  |
                  v
           FASTAPI BACKEND
                  |
                  v
          IMAGE PREPROCESSING
                  |
                  v
           DENSENET121 MODEL
                  |
          +-------+-------+
          |               |
          v               v
     CLASSIFICATION     GRAD-CAM
          |               |
          +-------+-------+
                  |
                  v
          API RESPONSE
                  |
                  v
         REACT RESULTS UI
                  |
          +-------+-------+
          |               |
          v               v
     PREDICTION       VISUALIZATION
          |
          v
      SESSION HISTORY
```

## 5. Dataset

**Dataset:** PneumoniaMNIST from MedMNIST.

The project uses the predefined training, validation, and testing splits.

| Split | Number of images |
|---|---:|
| Training | 4,708 |
| Validation | 524 |
| Testing | 624 |
| Total | 5,856 |

### Classes

- Class 0: Normal
- Class 1: Pneumonia

The 224 × 224 version is used for model training and inference. It is an upscaled version of the original low-resolution dataset.

The dataset contains pediatric chest X-ray images. Its scope and limitations should be considered when interpreting results.

Dataset information: https://medmnist.com/

## 6. Model Development

### DenseNet121

The project uses DenseNet121 with ImageNet-pretrained weights as the transfer learning starting point.

The classification layer is adapted for two output classes:

1. Normal
2. Pneumonia

The training process includes:

- Image resizing.
- Grayscale-to-three-channel conversion.
- ImageNet normalization.
- Training-time data augmentation.
- Weighted cross-entropy loss.
- Adam optimizer.
- GPU acceleration when CUDA is available.
- Mixed precision training when supported.

The model was trained for five epochs using a batch size of four.

### Model artifacts

The training workflow generates:

- `models/best_model.pth`
- `models/last_model.pth`
- `training_history.json`
- `test_metrics.json`

## 7. Model Evaluation

The following results were obtained on the predefined PneumoniaMNIST test split.

| Metric | Result |
|---|---:|
| Accuracy | 93.75% |
| Precision | 92.09% |
| Recall | 98.46% |
| F1-score | 95.17% |
| ROC-AUC | 98.83% |

### Confusion Matrix

| Actual / Predicted | Normal | Pneumonia |
|---|---:|---:|
| Normal | 201 | 33 |
| Pneumonia | 6 | 384 |

These results describe performance on this particular benchmark test split. They do not establish clinical accuracy or generalization to other hospitals, scanners, or patient populations.

## 8. Explainable AI – Grad-CAM

Grad-CAM is used to generate a visual explanation of the model's output.

The visualization highlights image regions that contributed to the model's classification.

The frontend displays:

- Original chest X-ray.
- Grad-CAM visualization.
- Prediction and model score.

Grad-CAM is not a lesion detector and does not confirm the presence, location, or severity of a disease.

## 9. Backend API

The backend is implemented using FastAPI.

### Available endpoints

| Method | Endpoint | Purpose |
|---|---|---|
| GET | `/` | API welcome/status |
| GET | `/health` | Backend and model health |
| POST | `/predict` | Image classification |
| POST | `/gradcam` | Grad-CAM generation |
| POST | `/analyze` | Classification and Grad-CAM together |

### API documentation

After starting the backend, open:

`http://127.0.0.1:8000/docs`

### Example analysis response

The combined analysis endpoint returns:

- Request status.
- Uploaded filename.
- Predicted class.
- Predicted label.
- Confidence score.
- Class probability scores.
- Grad-CAM image encoded as Base64.

## 10. Frontend

The React frontend provides:

- Image upload and preview.
- Analysis request submission.
- Classification result display.
- Confidence and probability visualization.
- Original X-ray and Grad-CAM comparison.
- Session-based analysis history.

The current history implementation is held in frontend memory. It is not a persistent medical-record database and is cleared when the application page is refreshed.

## 11. Installation and Setup

### Prerequisites

- Python 3.11
- Node.js and npm
- Git
- NVIDIA GPU and compatible CUDA-enabled PyTorch installation (optional)



### Clone the repository

```bash
git clone https://github.com/DSB025/AI-Assisted-Medical-Imaging-System.git
cd AI-Assisted-Medical-Imaging-System
```


### Backend setup

Create a virtual environment:

```bash
python -m venv venv
```

Activate it on Windows:

```powershell
.\venv\Scripts\activate
```

Install the project dependencies:

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

**Note:** For GPU acceleration, install a PyTorch build compatible with your NVIDIA GPU and CUDA environment. The listed PyTorch dependencies do not guarantee CUDA support on every machine.

Ensure the trained checkpoint is available at:

```text
models/best_model.pth
```

Start the backend from the project root:

```bash
python -m uvicorn main:app --app-dir backend --reload
```

Backend URL:

`http://127.0.0.1:8000`

API documentation:

`http://127.0.0.1:8000/docs`


### Frontend setup

Open another terminal:

```bash
cd frontend
npm install
npm install lucide-react
npm run dev
```

Frontend URL:

`http://localhost:5173`

Keep both backend and frontend servers running while using the application.

## 12. Project Structure

```text
AIML-MEDICAL-IMAGING/
│
├── backend/
│   ├── main.py
│   ├── routes/
│   └── services/
│       ├── __init__.py
│       └── model_service.py
│
├── frontend/
│   ├── public/
│   ├── src/
│   │   ├── App.jsx
│   │   ├── App.css
│   │   ├── index.css
│   │   └── main.jsx
│   ├── index.html
│   └── package.json
│
├── models/
│   └── best_model.pth
│
├── experiments/
│   └── gradcam/
│
├── data/
│
├── preprocess.py
├── train.py
├── gradcam.py
├── requirements.txt
└── README.md
```

The structure above describes the intended organization. Some generated data, experiment outputs, or optional files may differ in the local working copy.

## 13. Limitations

- The model is trained on a relatively small benchmark dataset.
- The dataset contains pediatric images and does not represent every patient population.
- The 224 × 224 images are upscaled from the original low-resolution images.
- The reported metrics do not demonstrate clinical readiness.
- Model scores are not calibrated clinical probabilities.
- Grad-CAM visualizations are approximate explanations.
- The application currently accepts JPEG and PNG images, not DICOM.
- Analysis history is session-based and is not persisted.
- The prototype does not include clinical authentication, authorization, or hospital-system integration.
- External clinical validation has not been performed.

## 14. Future Enhancements

- Persistent, privacy-aware analysis history.
- DICOM image support.
- Docker-based deployment.
- Cloud deployment.
- Model monitoring and evaluation.
- Additional chest X-ray datasets.
- External validation on independent datasets.
- Improved explainability and calibration.
- Authentication and role-based access control.
- Integration with medical imaging systems.

## 15. Project Status

The current prototype includes:

- Dataset preprocessing.
- DenseNet121 transfer learning.
- Model evaluation.
- Grad-CAM generation.
- FastAPI backend.
- React frontend.
- Frontend-backend integration.
- Session-based analysis history implementation.

Further validation, security hardening, documentation verification, and deployment work remain.

---

**MedVision AI – AI-Assisted Medical Imaging and Diagnosis System**

Developed as an educational AI/ML project.
