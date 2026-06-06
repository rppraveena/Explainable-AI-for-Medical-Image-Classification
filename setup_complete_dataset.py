"""
ONE FILE TO SETUP COMPLETE DATASET
Downloads and organizes: NORMAL + PNEUMONIA + TUBERCULOSIS
"""

import os
import shutil
import kagglehub
from pathlib import Path

print("="*60)
print("COMPLETE DATASET SETUP - ONE FILE")
print("NORMAL + PNEUMONIA + TUBERCULOSIS")
print("="*60)

# Create main folders
os.makedirs("data/final_dataset", exist_ok=True)
os.makedirs("data/final_dataset/NORMAL", exist_ok=True)
os.makedirs("data/final_dataset/PNEUMONIA", exist_ok=True)
os.makedirs("data/final_dataset/TUBERCULOSIS", exist_ok=True)

# =========================================================
# STEP 1: DOWNLOAD PNEUMONIA DATASET (has Normal + Pneumonia)
# =========================================================
print("\n📥 Step 1: Downloading Pneumonia dataset...")
pneumonia_path = kagglehub.dataset_download("paultimothymooney/chest-xray-pneumonia")
print(f"✅ Downloaded to: {pneumonia_path}")

# =========================================================
# STEP 2: DOWNLOAD TB DATASET
# =========================================================
print("\n📥 Step 2: Downloading Tuberculosis dataset...")
tb_path = kagglehub.dataset_download("tawsifurrahman/tuberculosis-tb-chest-xray-dataset")
print(f"✅ Downloaded to: {tb_path}")

# =========================================================
# STEP 3: COPY NORMAL IMAGES (from pneumonia dataset)
# =========================================================
print("\n📋 Step 3: Copying NORMAL images...")
normal_source = os.path.join(pneumonia_path, "chest_xray", "train", "NORMAL")
normal_count = 0

for f in os.listdir(normal_source)[:1500]:  # Take 1500
    if f.lower().endswith(('.jpg', '.jpeg', '.png')):
        src = os.path.join(normal_source, f)
        dst = os.path.join("data/final_dataset/NORMAL", f"normal_{normal_count}_{f}")
        shutil.copy2(src, dst)
        normal_count += 1
        if normal_count % 100 == 0:
            print(f"   Copied {normal_count} Normal images...")

print(f"✅ Copied {normal_count} Normal images")

# =========================================================
# STEP 4: COPY PNEUMONIA IMAGES (from pneumonia dataset)
# =========================================================
print("\n📋 Step 4: Copying PNEUMONIA images...")
pneumonia_source = os.path.join(pneumonia_path, "chest_xray", "train", "PNEUMONIA")
pneumonia_count = 0

for f in os.listdir(pneumonia_source)[:1500]:  # Take 1500
    if f.lower().endswith(('.jpg', '.jpeg', '.png')):
        src = os.path.join(pneumonia_source, f)
        dst = os.path.join("data/final_dataset/PNEUMONIA", f"pneumonia_{pneumonia_count}_{f}")
        shutil.copy2(src, dst)
        pneumonia_count += 1
        if pneumonia_count % 100 == 0:
            print(f"   Copied {pneumonia_count} Pneumonia images...")

print(f"✅ Copied {pneumonia_count} Pneumonia images")

# =========================================================
print("\n📋 Step 5: Copying TUBERCULOSIS images...")

# The correct folder name from your system
tb_source = os.path.join(tb_path, "TB_Chest_Radiography_Database")

if not os.path.exists(tb_source):
    print(f"❌ Path not found: {tb_source}")
    print("Looking for alternative paths...")
    
    # Try alternative paths
    alternatives = [
        os.path.join(tb_path, "TB_Chest_Radiography_Database"),
        os.path.join(tb_path, "TB"),
        os.path.join(tb_path, "tb"),
    ]
    
    for alt in alternatives:
        if os.path.exists(alt):
            tb_source = alt
            print(f"✅ Found: {alt}")
            break

print(f"📂 Using path: {tb_source}")

# Now look for the actual TB images (might be inside another folder)
tb_images_source = tb_source
if os.path.exists(os.path.join(tb_source, "TB")):
    tb_images_source = os.path.join(tb_source, "TB")
elif os.path.exists(os.path.join(tb_source, "Tuberculosis")):
    tb_images_source = os.path.join(tb_source, "Tuberculosis")

print(f"📂 Looking for images in: {tb_images_source}")

tb_count = 0
for f in os.listdir(tb_images_source):
    if f.lower().endswith(('.jpg', '.jpeg', '.png')):
        src = os.path.join(tb_images_source, f)
        dst = os.path.join("data/final_dataset/TUBERCULOSIS", f"tb_{tb_count}_{f}")
        shutil.copy2(src, dst)
        tb_count += 1
        if tb_count % 50 == 0:
            print(f"   Copied {tb_count} TB images...")

print(f"✅ Copied {tb_count} Tuberculosis images")# =========================================================
# FINAL SUMMARY
# =========================================================
print("\n" + "="*60)
print("🎉 DATASET READY!")
print("="*60)
print(f"NORMAL      : {normal_count} images")
print(f"PNEUMONIA   : {pneumonia_count} images")
print(f"TUBERCULOSIS: {tb_count} images")
print("-"*60)
print(f"TOTAL       : {normal_count + pneumonia_count + tb_count} images")
print("="*60)
print("\n📁 Location: data/final_dataset/")
print("\n✅ You now have 3 classes!")
print("   Use this path in image_loader.py")