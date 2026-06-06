"""
Predict using trained model on your dataset
"""

import numpy as np
import tensorflow as tf
from tensorflow.keras.models import load_model
from image_loader import XRayLoader
import json
import os

print("="*60)
print("CHEST X-RAY PREDICTION")
print("="*60)

# Load model
print("\n📂 Loading model...")
model = load_model('models/best_model.keras')

# Load class names
with open('models/class_names.json', 'r') as f:
    class_names = json.load(f)

print(f"✅ Model loaded! Classes: {class_names}")

# Create loader
loader = XRayLoader(target_size=(224, 224))

# Get a sample from each class
print("\n🖼️ Testing on sample images from each class...")

for class_name in class_names:
    class_path = f"data/final_dataset/{class_name}"
    
    if os.path.exists(class_path):
        # Get first image
        images = [f for f in os.listdir(class_path) 
                 if f.lower().endswith(('.jpg', '.jpeg', '.png'))]
        
        if images:
            img_path = os.path.join(class_path, images[0])
            print(f"\n📸 Testing {class_name}: {images[0]}")
            
            # Load and preprocess
            img = loader.load_image(img_path)
            img = np.expand_dims(img, axis=-1)  # Add channel dimension
            img = np.expand_dims(img, axis=0)   # Add batch dimension
            img = np.repeat(img, 3, axis=-1)    # Convert to 3-channel (RGB)
            
            # Predict
            predictions = model.predict(img, verbose=0)[0]
            predicted_class = np.argmax(predictions)
            confidence = predictions[predicted_class]
            
            # Show results
            print(f"   Actual: {class_name}")
            print(f"   Predicted: {class_names[predicted_class]} ({confidence*100:.1f}%)")
            
            # Show all probabilities
            print("   All probabilities:")
            for i, name in enumerate(class_names):
                print(f"      {name}: {predictions[i]*100:.1f}%")
        else:
            print(f"\n⚠️ No images found in {class_name} folder")
    else:
        print(f"\n⚠️ Path not found: {class_path}")

print("\n" + "="*60)
print("✅ Prediction test complete!")
print("="*60)

# Optional: Let user upload their own image
print("\n📤 To test your own X-ray image:")
print("   Save it to: uploads/test_image.jpg")
print("   Then run: python predict_one.py test_image.jpg")