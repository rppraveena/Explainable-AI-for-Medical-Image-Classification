"""
Complete Image Loader Module for ExplainableAI
Handles loading, preprocessing, and augmenting chest X-ray images
Supports: NORMAL, PNEUMONIA, TUBERCULOSIS, COVID-19
"""

import cv2
import numpy as np
import os
from pathlib import Path
import matplotlib.pyplot as plt
from sklearn.utils import shuffle
import random
from tqdm import tqdm

class XRayLoader:
    """
    Load and preprocess chest X-ray images for multi-class classification
    Supports pneumonia, tuberculosis, COVID-19, and normal cases
    """
    
    def __init__(self, target_size=(512, 512), normalize=True, augment=False):
        """
        Initialize loader
        
        Args:
            target_size: (height, width) to resize images to
            normalize: Whether to normalize pixel values to [0,1]
            augment: Whether to apply data augmentation
        """
        self.target_size = target_size
        self.normalize = normalize
        self.augment = augment
        self.class_names = []
        self.class_mapping = {}
        
    def load_image(self, image_path, grayscale=True):
        """
        Load a single X-ray image
        
        Args:
            image_path: Path to image file
            grayscale: Load as grayscale (True for X-rays)
        
        Returns:
            Loaded and preprocessed image
        """
        if not os.path.exists(image_path):
            raise FileNotFoundError(f"Image not found: {image_path}")
        
        # Read image
        if grayscale:
            img = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
        else:
            img = cv2.imread(image_path)
            if img is not None:
                img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        
        if img is None:
            raise ValueError(f"Could not load image: {image_path}")
        
        # Resize
        img = cv2.resize(img, self.target_size)
        
        # Normalize if requested
        if self.normalize:
            img = img.astype(np.float32) / 255.0
        
        return img
    
    def load_batch(self, image_paths, grayscale=True, show_progress=False):
        """
        Load multiple images
        
        Args:
            image_paths: List of paths to image files
            grayscale: Load as grayscale
            show_progress: Show progress bar
        
        Returns:
            Array of loaded images
        """
        images = []
        
        iterator = tqdm(image_paths) if show_progress else image_paths
        
        for path in iterator:
            try:
                img = self.load_image(path, grayscale)
                images.append(img)
            except Exception as e:
                print(f"Warning: Could not load {path}: {e}")
        
        return np.array(images)
    
    def load_dataset_from_folder(self, dataset_path, grayscale=True):
        """
        Load entire dataset from folder structure
        
        Expected structure:
        dataset_path/
            class_1/
                image1.jpg
                image2.jpg
            class_2/
                image1.jpg
                image2.jpg
        
        Args:
            dataset_path: Path to dataset folder
            grayscale: Load as grayscale
        
        Returns:
            images: Array of images
            labels: Array of labels
            class_names: List of class names
        """
        # Auto-detect classes
        self.class_names = self._detect_classes(dataset_path)
        self.class_mapping = {name: idx for idx, name in enumerate(self.class_names)}
        
        print(f"\n📂 Loading dataset from: {dataset_path}")
        print(f"🎯 Found classes: {', '.join(self.class_names)}")
        
        images = []
        labels = []
        class_counts = {}
        
        # Load images from each class folder
        for class_name in self.class_names:
            class_path = os.path.join(dataset_path, class_name)
            if not os.path.isdir(class_path):
                continue
                
            label = self.class_mapping[class_name]
            class_count = 0
            
            # Get all image files
            image_files = []
            for ext in ['*.jpg', '*.jpeg', '*.png', '*.JPG', '*.JPEG', '*.PNG']:
                image_files.extend(Path(class_path).glob(ext))
            
            print(f"   Loading {class_name}... ", end="")
            
            # Load each image
            for img_path in image_files:
                try:
                    img = self.load_image(str(img_path), grayscale)
                    images.append(img)
                    labels.append(label)
                    class_count += 1
                except Exception as e:
                    print(f"\n   Warning: Could not load {img_path.name}: {e}")
            
            class_counts[class_name] = class_count
            print(f"{class_count} images")
        
        print(f"\n✅ Total images loaded: {len(images)}")
        
        return np.array(images), np.array(labels), self.class_names
    
    def load_train_val_test(self, data_path, grayscale=True):
        """
        Load dataset with train/val/test split folders
        
        Expected structure:
        data_path/
            train/
                class_1/
                class_2/
            val/
                class_1/
                class_2/
            test/
                class_1/
                class_2/
        
        Args:
            data_path: Path to dataset with train/val/test folders
            grayscale: Load as grayscale
        
        Returns:
            Dictionary with train, val, test data
        """
        splits = ['train', 'val', 'validation', 'test']
        dataset = {}
        
        # Detect classes from train folder
        train_path = None
        for split in ['train', 'Train', 'TRAIN']:
            if os.path.exists(os.path.join(data_path, split)):
                train_path = os.path.join(data_path, split)
                break
        
        if train_path:
            self.class_names = self._detect_classes(train_path)
            self.class_mapping = {name: idx for idx, name in enumerate(self.class_names)}
        
        # Load each split
        for split_name in ['train', 'val', 'validation', 'test']:
            split_path = os.path.join(data_path, split_name)
            if os.path.exists(split_path):
                print(f"\n📂 Loading {split_name} split...")
                
                images, labels, _ = self.load_dataset_from_folder(split_path, grayscale)
                dataset[split_name] = {
                    'images': images,
                    'labels': labels
                }
                
                print(f"   → {len(images)} images loaded")
        
        return dataset
    
    def _detect_classes(self, folder_path):
        """Detect class names from folder structure"""
        classes = []
        for item in os.listdir(folder_path):
            item_path = os.path.join(folder_path, item)
            if os.path.isdir(item_path):
                # Skip common split folders
                if item.lower() not in ['train', 'test', 'val', 'validation']:
                    classes.append(item)
        return sorted(classes)
    
    def apply_augmentation(self, image):
        """
        Apply data augmentation to a single image
        
        Args:
            image: Input image
        
        Returns:
            Augmented image
        """
        if not self.augment:
            return image
        
        augmented = image.copy()
        
        # Random horizontal flip (50% chance)
        if random.random() > 0.5:
            augmented = cv2.flip(augmented, 1)
        
        # Random rotation (±10 degrees)
        if random.random() > 0.5:
            angle = random.uniform(-10, 10)
            h, w = augmented.shape[:2]
            M = cv2.getRotationMatrix2D((w/2, h/2), angle, 1)
            augmented = cv2.warpAffine(augmented, M, (w, h))
        
        # Random brightness adjustment
        if random.random() > 0.5:
            brightness_factor = random.uniform(0.8, 1.2)
            augmented = augmented * brightness_factor
            if self.normalize:
                augmented = np.clip(augmented, 0, 1)
        
        # Random contrast adjustment
        if random.random() > 0.5:
            contrast_factor = random.uniform(0.8, 1.2)
            mean = np.mean(augmented)
            augmented = (augmented - mean) * contrast_factor + mean
            if self.normalize:
                augmented = np.clip(augmented, 0, 1)
        
        return augmented
    
    def save_upload(self, uploaded_file, patient_id, visit_date):
        """
        Save uploaded X-ray to uploads folder
        
        Args:
            uploaded_file: File object from Flask upload
            patient_id: Patient ID
            visit_date: Date of visit
        
        Returns:
            Path where file was saved
        """
        # Create uploads folder if not exists
        upload_dir = os.path.join("uploads", patient_id)
        os.makedirs(upload_dir, exist_ok=True)
        
        # Generate filename
        filename = f"{patient_id}_{visit_date}.jpg"
        filepath = os.path.join(upload_dir, filename)
        
        # Save file
        uploaded_file.save(filepath)
        
        return filepath
    
    def create_data_generator(self, images, labels, batch_size=32, shuffle_data=True):
        """
        Create a generator for training
        
        Args:
            images: Array of images
            labels: Array of labels
            batch_size: Batch size
            shuffle_data: Whether to shuffle data
        
        Yields:
            Batches of (images, labels)
        """
        num_samples = len(images)
        indices = np.arange(num_samples)
        
        while True:
            if shuffle_data:
                indices = shuffle(indices)
            
            for start in range(0, num_samples, batch_size):
                end = min(start + batch_size, num_samples)
                batch_indices = indices[start:end]
                
                batch_images = []
                batch_labels = []
                
                for idx in batch_indices:
                    img = images[idx].copy()
                    
                    # Apply augmentation if enabled
                    if self.augment:
                        img = self.apply_augmentation(img)
                    
                    # Add channel dimension if needed
                    if len(img.shape) == 2:
                        img = np.expand_dims(img, axis=-1)
                    
                    batch_images.append(img)
                    batch_labels.append(labels[idx])
                
                yield np.array(batch_images), np.array(batch_labels)
    
    def get_class_weights(self, labels):
        """
        Calculate class weights for imbalanced datasets
        
        Args:
            labels: Array of labels
        
        Returns:
            Dictionary of class weights
        """
        from sklearn.utils.class_weight import compute_class_weight
        
        classes = np.unique(labels)
        weights = compute_class_weight('balanced', classes=classes, y=labels)
        
        return {cls: weight for cls, weight in zip(classes, weights)}
    
    def preprocess_for_model(self, images):
        """
        Preprocess images for model input
        
        Args:
            images: Array of images
        
        Returns:
            Preprocessed images ready for model
        """
        # Add channel dimension if missing
        if len(images.shape) == 3:
            images = np.expand_dims(images, axis=-1)
        
        # Ensure float32
        images = images.astype(np.float32)
        
        # If not normalized, normalize
        if images.max() > 1.0:
            images = images / 255.0
        
        return images
    
    def display_image(self, image, title="X-Ray Image", cmap='gray', figsize=(8, 8)):
        """
        Display an X-ray image
        
        Args:
            image: Image array
            title: Plot title
            cmap: Colormap (gray for X-rays)
            figsize: Figure size
        """
        plt.figure(figsize=figsize)
        
        if len(image.shape) == 2 or (len(image.shape) == 3 and image.shape[-1] == 1):
            plt.imshow(image.squeeze(), cmap=cmap)
        else:
            plt.imshow(image)
        
        plt.title(title)
        plt.axis('off')
        plt.tight_layout()
        plt.show()
    
    def display_comparison(self, original, processed, title1="Original", title2="Processed", figsize=(12, 6)):
        """
        Display side-by-side comparison
        
        Args:
            original: Original image
            processed: Processed/enhanced image
            title1: Title for original
            title2: Title for processed
            figsize: Figure size
        """
        fig, axes = plt.subplots(1, 2, figsize=figsize)
        
        # Original
        if len(original.shape) == 2 or (len(original.shape) == 3 and original.shape[-1] == 1):
            axes[0].imshow(original.squeeze(), cmap='gray')
        else:
            axes[0].imshow(original)
        axes[0].set_title(title1)
        axes[0].axis('off')
        
        # Processed
        if len(processed.shape) == 2 or (len(processed.shape) == 3 and processed.shape[-1] == 1):
            axes[1].imshow(processed.squeeze(), cmap='gray')
        else:
            axes[1].imshow(processed)
        axes[1].set_title(title2)
        axes[1].axis('off')
        
        plt.tight_layout()
        plt.show()
    
    def display_batch(self, images, labels=None, class_names=None, num_images=9, figsize=(12, 12)):
        """
        Display a grid of images
        
        Args:
            images: Array of images
            labels: Array of labels (optional)
            class_names: List of class names (optional)
            num_images: Number of images to display
            figsize: Figure size
        """
        num_images = min(num_images, len(images))
        cols = int(np.ceil(np.sqrt(num_images)))
        rows = int(np.ceil(num_images / cols))
        
        fig, axes = plt.subplots(rows, cols, figsize=figsize)
        axes = axes.flatten() if rows * cols > 1 else [axes]
        
        for i in range(num_images):
            if len(images[i].shape) == 2 or (len(images[i].shape) == 3 and images[i].shape[-1] == 1):
                axes[i].imshow(images[i].squeeze(), cmap='gray')
            else:
                axes[i].imshow(images[i])
            
            if labels is not None:
                label = labels[i]
                if class_names:
                    title = class_names[label]
                else:
                    title = f"Class {label}"
                axes[i].set_title(title)
            
            axes[i].axis('off')
        
        # Hide empty subplots
        for i in range(num_images, len(axes)):
            axes[i].axis('off')
        
        plt.tight_layout()
        plt.show()
    
    def get_dataset_summary(self, images, labels, class_names):
        """
        Get summary statistics of dataset
        
        Args:
            images: Array of images
            labels: Array of labels
            class_names: List of class names
        
        Returns:
            Dictionary with dataset summary
        """
        summary = {
            'total_images': len(images),
            'image_shape': images[0].shape if len(images) > 0 else None,
            'num_classes': len(class_names),
            'class_names': class_names,
            'class_distribution': {}
        }
        
        for idx, class_name in enumerate(class_names):
            count = np.sum(labels == idx)
            percentage = (count / len(labels)) * 100
            summary['class_distribution'][class_name] = {
                'count': int(count),
                'percentage': percentage
            }
        
        return summary
    
    def print_dataset_summary(self, images, labels, class_names):
        """
        Print formatted dataset summary
        
        Args:
            images: Array of images
            labels: Array of labels
            class_names: List of class names
        """
        summary = self.get_dataset_summary(images, labels, class_names)
        
        print("\n" + "="*60)
        print("DATASET SUMMARY")
        print("="*60)
        print(f"Total images: {summary['total_images']}")
        print(f"Image shape: {summary['image_shape']}")
        print(f"Number of classes: {summary['num_classes']}")
        print("-"*60)
        print("Class Distribution:")
        
        for class_name, stats in summary['class_distribution'].items():
            bar = "█" * int(stats['percentage'] / 2)
            print(f"  {class_name:15s} [{bar:25s}] {stats['count']:5d} ({stats['percentage']:.1f}%)")
        
        print("="*60)


# =========================================================
# TEST THE MODULE
# =========================================================
if __name__ == "__main__":
    print("="*60)
    print("TESTING XRAY LOADER MODULE")
    print("="*60)
    
    # Create loader
    loader = XRayLoader(target_size=(512, 512), augment=True)
    
    # Test 1: Check if dataset exists
    possible_paths = [
        "data/chest_xray_multiclass",
        "data/chest_xray",
        "data/tuberculosis-tb-chest-xray-dataset"
    ]
    
    dataset_path = None
    for path in possible_paths:
        if os.path.exists(path):
            dataset_path = path
            print(f"\n✅ Found dataset at: {path}")
            break
    
    if dataset_path:
        # Test 2: Detect classes
        print("\n🔍 Detecting classes...")
        classes = loader._detect_classes(dataset_path)
        print(f"   Found classes: {classes}")
        
        # Test 3: Load a sample image
        print("\n📸 Loading sample image...")
        for class_name in classes[:1]:  # First class only
            class_path = os.path.join(dataset_path, class_name)
            if os.path.isdir(class_path):
                image_files = list(Path(class_path).glob("*.jp*g"))[:1]
                if image_files:
                    img_path = str(image_files[0])
                    img = loader.load_image(img_path)
                    print(f"   ✅ Loaded: {os.path.basename(img_path)}")
                    print(f"   Shape: {img.shape}")
                    print(f"   Min: {img.min():.3f}, Max: {img.max():.3f}")
                    
                    # Test augmentation
                    print("\n🔄 Testing augmentation...")
                    augmented = loader.apply_augmentation(img)
                    print(f"   Augmented shape: {augmented.shape}")
                    
                    # Display comparison
                    loader.display_comparison(img, augmented, "Original", "Augmented")
                    break
    else:
        print("\n⚠️  No dataset found. Create test data instead.")
        
        # Create dummy test data
        print("\n🖼️ Creating dummy test images...")
        dummy_images = np.random.rand(100, 512, 512).astype(np.float32)
        dummy_labels = np.random.randint(0, 4, 100)
        dummy_class_names = ['NORMAL', 'PNEUMONIA', 'TUBERCULOSIS', 'COVID-19']
        
        # Test data generator
        print("\n🔄 Testing data generator...")
        generator = loader.create_data_generator(dummy_images, dummy_labels, batch_size=8)
        batch_x, batch_y = next(generator)
        print(f"   Batch shape: {batch_x.shape}")
        print(f"   Labels shape: {batch_y.shape}")
        
        # Test class weights
        print("\n⚖️ Testing class weights...")
        weights = loader.get_class_weights(dummy_labels)
        print(f"   Class weights: {weights}")
        
        # Test summary
        loader.print_dataset_summary(dummy_images, dummy_labels, dummy_class_names)
    
    print("\n✅ Image Loader module test complete!")