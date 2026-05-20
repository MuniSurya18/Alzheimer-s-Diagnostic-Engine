# Alzheimer's Diagnostic Engine 🧠🔬

An advanced deep learning diagnostic solution for Alzheimer's Disease Stage Classification. This repository features a production-ready **FastAPI Diagnostic Web Server** with a premium web UI and the **Dual-Teacher Knowledge Distillation (KD) Training Pipeline** used to train high-accuracy, lightweight neural network models.

---

## 🌟 Key Features

* **Dual-Teacher Knowledge Distillation:** Uses two powerful pre-trained models (EfficientNetB7 & ResNet50) as "Teachers" to distill knowledge into a lightweight, custom CNN "Student" model, achieving high accuracy with a 70% reduction in inference latency.
* **FastAPI Inference Server:** Robust asynchronous backend supporting rapid inference (`/api/predict`) with comprehensive exception handling, cross-origin resource sharing (CORS), and static asset hosting.
* **Premium Web UI:** Sleek, modern, and responsive user interface utilizing CSS Glassmorphism, real-time file upload parsing, diagnostic visualization charts, and patient report generation.
* **Cross-Platform Scripts:** One-click startup scripts (`.bat`) for seamless orchestration and launching.

---

## 📁 Repository Structure

```text
Alzheimers_Diagnostic_Engine/
├── README.md               # You are here!
├── .gitignore              # Git ignore rules
├── web_app/                # Diagnostic Web Application
│   ├── api.py              # FastAPI back-end router and prediction API
│   ├── requirements_api.txt# Dependencies for running the web application
│   ├── LAUNCH_DIAGNOSTIC_APP.bat # Launcher script
│   ├── run_modern.bat      # Uvicorn startup script
│   └── static/             # Premium Frontend Assets
│       ├── index.html      # Main application page
│       ├── styles.css      # Harmonious visual styling
│       ├── app.js          # Core frontend logic & chart generation
│       └── logo.png        # Application logo
└── training_pipeline/      # Knowledge Distillation Training Pipeline
    ├── model_architectures.py # Teacher, Student, and Distillation configurations
    ├── train_kd.py         # Knowledge distillation orchestrator
    ├── data_processing.py  # Image preprocessing & augmentation utilities
    ├── Classification.py   # Multi-class evaluation metrics
    ├── Student_Model.py    # Standalone student architecture baseline
    ├── Teacher_Model.py    # Pretrained teacher transfer learning
    ├── generate_review_notebook.py # Training walkthrough generator
    └── requirements.txt    # Training & machine learning dependencies
```

---

## ⚡ Quickstart Guide

### 1. Diagnostic Web Application (Frontend + Inference Server)

#### Setup the Model Binary
To run the diagnostic web application, you need to place the trained model binary in the `web_app/` folder.
* Download the trained model binary (`CNN-Model.keras`, ~199MB).
* Place it directly under: `web_app/CNN-Model.keras`.

#### Install Web App Dependencies
We recommend setting up a virtual environment:
```bash
cd web_app
python -m venv venv
venv\Scripts\activate
pip install -r requirements_api.txt
```

#### Run the Server
Launch the server using the modern batch script or direct execution:
```bash
# Double click LAUNCH_DIAGNOSTIC_APP.bat or run:
python api.py
```
Open your browser and navigate to `http://localhost:8005` to access the premium Diagnostic Dashboard.

---

### 2. Training Pipeline (Dual-Teacher KD)

To retrain the model or explore the training code, navigate to the `training_pipeline` directory.

#### Install ML & Training Dependencies
```bash
cd training_pipeline
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
```

#### Run Training
Make sure your dataset structured by classes (`MildDemented`, `ModerateDemented`, `NonDemented`, `VeryMildDemented`) is configured correctly, and run:
```bash
python train_kd.py
```

---

## 🛠️ Technology Stack

* **Inference Server:** FastAPI, Uvicorn, Python-Multipart
* **Deep Learning Framework:** TensorFlow 2.x, Keras, NumPy
* **Image Processing:** Pillow (PIL)
* **Frontend:** HTML5, CSS3 (Glassmorphism, CSS Custom Properties), JavaScript (ES6+), Canvas / Charts

---

## 🧑‍💻 Contributing & Authors

* **Git Author:** Munisurya18 (`munisurya2004@gmail.com`)
* Created as a fully functional and scalable medical auxiliary model for neurological disease diagnostic support.

---
*Disclaimer: This tool is an AI auxiliary diagnostic system designed for clinical reference and research support. It should not be used as a primary diagnostic tool without consulting qualified medical personnel.*
