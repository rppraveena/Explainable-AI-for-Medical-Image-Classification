"""
SIMPLE WORKING GRAD-CAM - No complex gradients!
Shows attention using occlusion sensitivity
"""

import numpy as np
import tensorflow as tf
from tensorflow.keras.models import load_model
import cv2
import matplotlib.pyplot as plt
import os
import json

print("="*60)
print("SIMPLE ATTENTION VISUALIZATION")
print("(Shows which areas affect the prediction)")
print("="*60)

# Load model
model = load_model('models/best_model.keras')

# Load class names
with open('models/class_names.json', 'r') as f:
    class_names = json.load(f)

print(f"\n✅ Model loaded! Classes: {class_names}")

def get_attention_map(img, model, class_idx, patch_size=32):
    """
    Create attention map by occluding parts of the image
    and seeing how prediction changes
    """
    h, w = img.shape[:2]
    attention = np.zeros((h, w))
    
    # Resize for model
    img_resized = cv2.resize(img, (224, 224))
    original_pred = model.predict(np.expand_dims(img_resized/255.0, axis=0), verbose=0)[0][class_idx]
    
    # Create patches
    for y in range(0, h, patch_size):
        for x in range(0, w, patch_size):
            # Create occluded image
            img_occluded = img.copy()
            img_occluded[y:y+patch_size, x:x+patch_size] = 0
            
            # Resize and predict
            occluded_resized = cv2.resize(img_occluded, (224, 224))
            new_pred = model.predict(np.expand_dims(occluded_resized/255.0, axis=0), verbose=0)[0][class_idx]
            
            # Importance = how much prediction drops
            importance = original_pred - new_pred
            attention[y:y+patch_size, x:x+patch_size] = max(importance, 0)
    
    # Normalize
    if attention.max() > 0:
        attention = attention / attention.max()
    
    return attention

# Test on sample images
print("\n🔍 Analyzing images...")

test_cases = [
    ("data/final_dataset/NORMAL", "NORMAL"),
    ("data/final_dataset/PNEUMONIA", "PNEUMONIA"),
    ("data/final_dataset/TUBERCULOSIS", "TUBERCULOSIS")
]

for folder, class_name in test_cases:
    files = [f for f in os.listdir(folder) if f.lower().endswith(('.jpg', '.jpeg', '.png'))]
    if not files:
        continue
    
    img_path = os.path.join(folder, files[0])
    print(f"\n🖼️ Processing: {class_name}")
    
    # Load image
    img = cv2.imread(img_path)
    img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    
    # Get prediction
    img_resized = cv2.resize(img_rgb, (224, 224))
    pred = model.predict(np.expand_dims(img_resized/255.0, axis=0), verbose=0)[0]
    pred_class = np.argmax(pred)
    confidence = pred[pred_class]
    
    print(f"   Predicted: {class_names[pred_class]} ({confidence*100:.1f}%)")
    
    # Get attention map
    print(f"   Computing attention map (may take 10-20 seconds)...")
    attention = get_attention_map(img_rgb, model, pred_class)
    
    # Resize attention to original
    attention_resized = cv2.resize(attention, (img_rgb.shape[1], img_rgb.shape[0]))
    
    # Create overlay
    heatmap_color = cv2.applyColorMap(np.uint8(255 * attention_resized), cv2.COLORMAP_JET)
    heatmap_color = cv2.cvtColor(heatmap_color, cv2.COLOR_BGR2RGB)
    overlay = cv2.addWeighted(img_rgb, 0.6, heatmap_color, 0.4, 0)
    
    # Display
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    
    axes[0].imshow(img_rgb)
    axes[0].set_title(f"Original: {class_name}")
    axes[0].axis('off')
    
    axes[1].imshow(attention_resized, cmap='hot')
    axes[1].set_title("Important Areas (Hot = More Important)")
    axes[1].axis('off')
    
    axes[2].imshow(overlay)
    axes[2].set_title(f"Overlay: {class_names[pred_class]} ({confidence*100:.1f}%)")
    axes[2].axis('off')
    
    plt.tight_layout()
    plt.savefig(f'attention_{class_name}.png', dpi=150, bbox_inches='tight')
    plt.show()
    
    print(f"   ✅ Saved: attention_{class_name}.png")

print("\n" + "="*60)
print("✅ COMPLETE!")
print("\n💡 How it works:")
print("   - We block parts of the image and see how prediction changes")
print("   - If blocking an area drops confidence → that area is important")
print("   - Red/Hot areas = Where the model is focusing")
print("="*60)