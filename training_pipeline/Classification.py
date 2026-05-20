import os
import cv2
import numpy as np
import tensorflow as tf
from Student_Model import build_student_model

# Mapping arrays representing the 4 stages of Alzheimer's
CLASS_NAMES = ["MildDemented", "ModerateDemented", "NonDemented", "VeryMildDemented"]
DIAGNOSIS_MAPPING = {
    "NonDemented": "CN (Cognitive Normal)",
    "VeryMildDemented": "MCI (Mild Cognitive Impairment)",
    "MildDemented": "Mild AD (Alzheimer's Disease)",
    "ModerateDemented": "Moderate AD"
}

def load_and_preprocess_mri(image_path, target_size=(224, 224)):
    \"\"\"
    Loads and normalizes the raw MRI scan for student model inference.
    \"\"\"
    if not os.path.exists(image_path):
        raise FileNotFoundError(f"Cannot find MRI scan at {image_path}")

    # Read image
    img = cv2.imread(image_path)
    img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    
    # Resize to match network requirement
    img_resized = cv2.resize(img_rgb, target_size)
    
    # Normalize between 0 and 1
    image_array = np.array(img_resized, dtype=np.float32) / 255.0
    
    # Expand dimensions to match Batch Shape (1, 224, 224, 3)
    return np.expand_dims(image_array, axis=0)

def classify_mri_scan(student_model, image_path):
    \"\"\"
    Performs real-time diagnostic classification using the highly-efficient trained student model.
    \"\"\"
    print(f"\\n--- Initiating Diagnostic Classification ---")
    print(f"Target Scan: {image_path}")
    
    # 1. Preprocess
    input_tensor = load_and_preprocess_mri(image_path)
    
    # 2. Extract Features & Predict (Sub-second inference speed due to student efficiency)
    raw_logits = student_model.predict(input_tensor, verbose=0)
    
    # 3. Softmax activation to convert raw logits to Confidences (%)
    probabilities = tf.nn.softmax(raw_logits, axis=1).numpy()[0]
    
    # 4. Map outputs to Diagnosis Stage
    class_index = np.argmax(probabilities)
    raw_class = CLASS_NAMES[class_index]
    confidence_score = probabilities[class_index] * 100
    
    final_diagnosis = DIAGNOSIS_MAPPING.get(raw_class, "Unknown")
    
    print("------------------------------------------")
    print(f"Raw Extracted Class : {raw_class}")
    print(f"System Confidence   : {confidence_score:.2f}%")
    print(f"FINAL DX STAGE      : {final_diagnosis}")
    print("------------------------------------------")
    
    return final_diagnosis, confidence_score

if __name__ == "__main__":
    # 1. Initialize the Student model pipeline
    print("Loading Knowledge-Distilled Student Model...")
    active_model = build_student_model()
    
    # Example: In a real system, weights would be loaded here:
    # active_model.load_weights("Student_Distilled_Weights.h5")
    
    # 2. Path to a sample patient MRI Scan
    # (Assuming the original Dataset path exists relatively)
    sample_scan = r"..\\Dataset\\test\\NonDemented\\26 (62).jpg"
    
    # 3. Predict mapping
    if os.path.exists(sample_scan):
        classify_mri_scan(active_model, sample_scan)
    else:
        print(f"\\n[!] Awaiting patient scan input. Please supply a valid MRI image path.")
