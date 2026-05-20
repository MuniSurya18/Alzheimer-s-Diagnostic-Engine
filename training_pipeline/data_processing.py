import os
import cv2
import numpy as np

def apply_nlme_denoise(image: np.ndarray) -> np.ndarray:
    \"\"\"
    Applies Non-Local Means (NLME) Denoising to the MRI slice.
    This preserves structural edges (like ventricles) while removing Gaussian noise.
    \"\"\"
    # Assuming input is an 8-bit image for standard OpenCV fastNlMeansDenoising
    return cv2.fastNlMeansDenoising(image, None, h=10, templateWindowSize=7, searchWindowSize=21)

def skull_strip_mri(image: np.ndarray) -> np.ndarray:
    \"\"\"
    Simulated skull-stripping function using Otsu's thresholding and morphological operations.
    In a full pipeline, this might use libraries like SimpleITK or FreeSurfer.
    \"\"\"
    _, mask = cv2.threshold(image, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    
    # Morphological closing to fill holes in the brain mask
    kernel = np.ones((5, 5), np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
    
    # Apply mask
    brain_extracted = cv2.bitwise_and(image, image, mask=mask)
    return brain_extracted

def preprocess_mri_pipeline(image_path: str, target_size=(224, 224)) -> np.ndarray:
    \"\"\"
    Full preprocessing pipeline representing the data flow diagram.
    \"\"\"
    img = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise FileNotFoundError(f"Image not found: {image_path}")
        
    img_stripped = skull_strip_mri(img)
    img_denoised = apply_nlme_denoise(img_stripped)
    
    # Resize for Transformer models
    img_resized = cv2.resize(img_denoised, target_size)
    
    # Convert back to RGB for pre-trained weights compatibility
    img_rgb = cv2.cvtColor(img_resized, cv2.COLOR_GRAY2RGB)
    
    # Normalize between 0 and 1
    return img_rgb.astype('float32') / 255.0
