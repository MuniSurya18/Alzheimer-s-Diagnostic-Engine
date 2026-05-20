import os
import uvicorn
from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.staticfiles import StaticFiles
from fastapi.responses import JSONResponse
from fastapi.middleware.cors import CORSMiddleware
import tensorflow as tf
from PIL import Image
import numpy as np
import io

# Initialize FastAPI app
app = FastAPI(title="Alzheimer's Diagnostic API")

# Allow CORS for easy web dev
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Setup Global variables
model = None
CLASSES = ['MildDemented', 'ModerateDemented', 'NonDemented', 'VeryMildDemented']
READABLE_CLASSES = {
    'MildDemented': 'MCI (Mild Cognitive Impairment)',
    'ModerateDemented': 'A-AD (Full Alzheimer Disease)',
    'NonDemented': 'CN (Cognitive Normal)',
    'VeryMildDemented': 'MCI (Mild Cognitive Impairment)'
}

# Ensure static directory for frontend exists
static_dir = os.path.join(os.path.dirname(__file__), "static")
if not os.path.exists(static_dir):
    os.makedirs(static_dir)

@app.on_event("startup")
async def load_model_on_startup():
    global model
    model_path = os.path.join(os.path.dirname(__file__), 'CNN-Model.keras')
    try:
        # Load the ML model synchronously (safe during startup event)
        model = tf.keras.models.load_model(model_path)
        print("Model loaded successfully.")
    except Exception as e:
        print(f"Error loading model: {e}")

@app.post("/api/predict")
async def predict(file: UploadFile = File(...)):
    global model
    if model is None:
        raise HTTPException(status_code=503, detail="Machine learning model failed to initialize on the server.")
    
    if not file.filename.lower().endswith(('png', 'jpg', 'jpeg')):
         raise HTTPException(status_code=400, detail="Invalid file type. Please upload a JPG or PNG.")

    try:
        contents = file.file.read()
        image = Image.open(io.BytesIO(contents)).convert('RGB')
    except Exception as e:
        raise HTTPException(status_code=400, detail="Corrupted or invalid image file.")
        
    try:
        # Preprocess exactly as in the Streamlit app
        img = image.resize((224, 224))
        img_array = np.array(img)
        img_array = np.expand_dims(img_array, axis=0)
        
        # Execute Neural Network Prediction
        predictions = model.predict(img_array)
        class_idx = int(np.argmax(predictions))
        confidence = float(predictions[0][class_idx]) * 100.0
        
        raw_class = CLASSES[class_idx]
        predicted_class = READABLE_CLASSES[raw_class]
        
        return JSONResponse(content={
            "status": "success",
            "predicted_stage": predicted_class,
            "raw_class": raw_class,
            "confidence": round(confidence, 2),
            "message": "Analysis completed successfully."
        })
    except Exception as e:
        import traceback
        with open("error_log.txt", "w") as f:
            f.write(traceback.format_exc())
        raise HTTPException(status_code=500, detail=f"Inference error: {str(e)}")
        raise HTTPException(status_code=500, detail=f"Inference error: {str(e)}")

# Mount static files at root
app.mount("/", StaticFiles(directory=static_dir, html=True), name="static")

if __name__ == "__main__":
    import threading
    print("Starting API Server over port 8005...")
    # Typically uvicorn is run via command line, but programmatically is easier here.
    uvicorn.run("api:app", host="0.0.0.0", port=8005)
