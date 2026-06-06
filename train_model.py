"""
Train a CNN Model for Chest X-Ray Classification
Classes: NORMAL, PNEUMONIA, TUBERCULOSIS
"""

import os
import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
from tensorflow.keras.models import Sequential
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.callbacks import ModelCheckpoint, EarlyStopping, ReduceLROnPlateau
import matplotlib.pyplot as plt
from sklearn.metrics import classification_report, confusion_matrix
import seaborn as sns

print("="*60)
print("CHEST X-RAY CLASSIFICATION MODEL TRAINING")
print("NORMAL vs PNEUMONIA vs TUBERCULOSIS")
print("="*60)

# =========================================================
# CONFIGURATION
# =========================================================
IMG_SIZE = (224, 224)
BATCH_SIZE = 32
EPOCHS = 20
NUM_CLASSES = 3
CLASS_NAMES = ['NORMAL', 'PNEUMONIA', 'TUBERCULOSIS']

# Dataset path
DATASET_PATH = "data/final_dataset"

print(f"\n📂 Dataset: {DATASET_PATH}")
print(f"🎯 Classes: {CLASS_NAMES}")
print(f"📐 Image size: {IMG_SIZE}")
print(f"📦 Batch size: {BATCH_SIZE}")

# =========================================================
# DATA AUGMENTATION & LOADING
# =========================================================
print("\n📊 Preparing data generators...")

# Training data augmentation
train_datagen = ImageDataGenerator(
    rescale=1./255,
    rotation_range=15,
    width_shift_range=0.1,
    height_shift_range=0.1,
    shear_range=0.1,
    zoom_range=0.1,
    horizontal_flip=True,
    fill_mode='nearest',
    validation_split=0.2  # Use 20% for validation
)

# Validation data (only rescale)
val_datagen = ImageDataGenerator(
    rescale=1./255,
    validation_split=0.2
)

# Load training data
print("\n📂 Loading training data...")
train_generator = train_datagen.flow_from_directory(
    DATASET_PATH,
    target_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    class_mode='categorical',
    subset='training',
    shuffle=True,
    classes=CLASS_NAMES
)

# Load validation data
print("\n📂 Loading validation data...")
val_generator = val_datagen.flow_from_directory(
    DATASET_PATH,
    target_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    class_mode='categorical',
    subset='validation',
    shuffle=False,
    classes=CLASS_NAMES
)

print(f"\n✅ Training samples: {train_generator.samples}")
print(f"✅ Validation samples: {val_generator.samples}")

# =========================================================
# BUILD THE MODEL
# =========================================================
print("\n🏗️ Building CNN model...")

model = Sequential([
    # First Convolutional Block
    layers.Conv2D(32, (3, 3), activation='relu', input_shape=(224, 224, 3)),
    layers.MaxPooling2D(2, 2),
    
    # Second Convolutional Block
    layers.Conv2D(64, (3, 3), activation='relu'),
    layers.MaxPooling2D(2, 2),
    
    # Third Convolutional Block
    layers.Conv2D(128, (3, 3), activation='relu'),
    layers.MaxPooling2D(2, 2),
    
    # Fourth Convolutional Block
    layers.Conv2D(256, (3, 3), activation='relu'),
    layers.MaxPooling2D(2, 2),
    
    # Flatten and Dense Layers
    layers.Flatten(),
    layers.Dropout(0.5),
    layers.Dense(512, activation='relu'),
    layers.Dropout(0.3),
    layers.Dense(256, activation='relu'),
    layers.Dense(NUM_CLASSES, activation='softmax')
])

# Compile the model
model.compile(
    optimizer='adam',
    loss='categorical_crossentropy',
    metrics=['accuracy', keras.metrics.Precision(), keras.metrics.Recall()]
)

model.summary()

# =========================================================
# CALLBACKS
# =========================================================
print("\n⚙️ Setting up callbacks...")

# Save best model
checkpoint = ModelCheckpoint(
    'models/best_model.keras',
    monitor='val_accuracy',
    save_best_only=True,
    mode='max',
    verbose=1
)

# Early stopping
early_stop = EarlyStopping(
    monitor='val_loss',
    patience=5,
    restore_best_weights=True,
    verbose=1
)

# Reduce learning rate
reduce_lr = ReduceLROnPlateau(
    monitor='val_loss',
    factor=0.2,
    patience=3,
    min_lr=0.00001,
    verbose=1
)

callbacks = [checkpoint, early_stop, reduce_lr]

# =========================================================
# TRAIN THE MODEL
# =========================================================
print("\n🚀 Starting training...")
print("="*60)

history = model.fit(
    train_generator,
    steps_per_epoch=train_generator.samples // BATCH_SIZE,
    epochs=EPOCHS,
    validation_data=val_generator,
    validation_steps=val_generator.samples // BATCH_SIZE,
    callbacks=callbacks
)

# =========================================================
# EVALUATE THE MODEL
# =========================================================
print("\n📊 Evaluating model...")

# Load best model
model.load_weights('models/best_model.keras')

# Get predictions
val_generator.reset()
predictions = model.predict(val_generator)
predicted_classes = np.argmax(predictions, axis=1)
true_classes = val_generator.classes

# Classification report
print("\n📈 Classification Report:")
print("="*60)
print(classification_report(true_classes, predicted_classes, 
                           target_names=CLASS_NAMES))

# =========================================================
# PLOT TRAINING HISTORY
# =========================================================
print("\n📊 Plotting training history...")

fig, axes = plt.subplots(1, 2, figsize=(12, 4))

# Accuracy plot
axes[0].plot(history.history['accuracy'], label='Training Accuracy')
axes[0].plot(history.history['val_accuracy'], label='Validation Accuracy')
axes[0].set_title('Model Accuracy')
axes[0].set_xlabel('Epoch')
axes[0].set_ylabel('Accuracy')
axes[0].legend()
axes[0].grid(True)

# Loss plot
axes[1].plot(history.history['loss'], label='Training Loss')
axes[1].plot(history.history['val_loss'], label='Validation Loss')
axes[1].set_title('Model Loss')
axes[1].set_xlabel('Epoch')
axes[1].set_ylabel('Loss')
axes[1].legend()
axes[1].grid(True)

plt.tight_layout()
plt.savefig('models/training_history.png')
print("✅ Training history saved to: models/training_history.png")

# Confusion matrix
print("\n📊 Creating confusion matrix...")
cm = confusion_matrix(true_classes, predicted_classes)
plt.figure(figsize=(8, 6))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
            xticklabels=CLASS_NAMES, yticklabels=CLASS_NAMES)
plt.title('Confusion Matrix')
plt.ylabel('True Label')
plt.xlabel('Predicted Label')
plt.tight_layout()
plt.savefig('models/confusion_matrix.png')
print("✅ Confusion matrix saved to: models/confusion_matrix.png")

# =========================================================
# SAVE MODEL IN DIFFERENT FORMATS
# =========================================================
print("\n💾 Saving model...")

# Save as H5 format
model.save('models/chest_xray_model.h5')
print("✅ Model saved as: models/chest_xray_model.h5")

# Save class names
import json
with open('models/class_names.json', 'w') as f:
    json.dump(CLASS_NAMES, f)
print("✅ Class names saved to: models/class_names.json")

# =========================================================
# FINAL SUMMARY
# =========================================================
print("\n" + "="*60)
print("✅ TRAINING COMPLETE!")
print("="*60)
print(f"\nBest Validation Accuracy: {max(history.history['val_accuracy'])*100:.2f}%")
print(f"Model saved at: models/best_model.keras")
print(f"Training plots: models/training_history.png")
print(f"Confusion matrix: models/confusion_matrix.png")
print("\n🎯 Your model is ready for predictions!")