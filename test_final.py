"""
Simple test for final dataset
"""

from image_loader import XRayLoader

print("="*50)
print("TESTING FINAL DATASET")
print("="*50)

loader = XRayLoader()
path = 'data/final_dataset'

print(f"\n📂 Loading from: {path}")

images, labels, class_names = loader.load_dataset_from_folder(path)

print(f"\n✅ Loaded {len(images)} images")
print(f"📋 Classes: {class_names}")
print(f"📊 Image shape: {images[0].shape}")

print("\n📈 Distribution:")
for i, name in enumerate(class_names):
    count = sum(labels == i)
    print(f"   {name}: {count} images")

print("\n" + "="*50)
input("Press Enter to exit...")