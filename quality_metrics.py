"""
Image Quality Metrics Module
Calculate noise, contrast, sharpness, SNR for X-ray images
"""

import numpy as np
import cv2
from scipy import ndimage
from skimage import metrics

class QualityMetrics:
    """
    Calculate image quality metrics for X-rays
    """
    
    def __init__(self):
        self.metrics = {}
    
    def calculate_all(self, image):
        """
        Calculate all quality metrics
        
        Args:
            image: Input image (grayscale, normalized [0,1] or [0,255])
        
        Returns:
            Dictionary with all metrics
        """
        # Ensure image is in correct format
        if image.max() <= 1.0:
            img_uint8 = (image * 255).astype(np.uint8)
        else:
            img_uint8 = image.astype(np.uint8)
            image = image.astype(np.float32) / 255.0
        
        self.metrics = {
            'noise': self.estimate_noise(image),
            'contrast': self.contrast_index(image),
            'sharpness': self.sharpness_metric(image),
            'snr': self.snr_db(image),
            'brisque': self.brisque_score(img_uint8),
            'entropy': self.entropy(image)
        }
        
        return self.metrics
    
    def estimate_noise(self, image, patch_size=8):
        """
        Estimate noise level using local patches
        
        Args:
            image: Input image
            patch_size: Size of patches to analyze
        
        Returns:
            Estimated noise variance (0-1 scale)
        """
        h, w = image.shape
        noise_estimates = []
        
        # Sample patches
        for i in range(0, h-patch_size, patch_size):
            for j in range(0, w-patch_size, patch_size):
                patch = image[i:i+patch_size, j:j+patch_size]
                # Use local variance as noise estimate
                noise_estimates.append(np.var(patch))
        
        # Return median of local variances
        noise_var = np.median(noise_estimates)
        
        # Normalize to [0,1] (assuming max possible noise ~0.25 for normalized images)
        normalized = min(noise_var * 4, 1.0)
        
        return float(normalized)
    
    def contrast_index(self, image):
        """
        Calculate contrast index (standard deviation)
        
        Args:
            image: Input image
        
        Returns:
            Contrast index (0-1 scale)
        """
        # Standard deviation as contrast measure
        contrast = np.std(image)
        
        # For normalized images, max std is about 0.5
        # Normalize to [0,1]
        normalized = min(contrast * 2, 1.0)
        
        return float(normalized)
    
    def sharpness_metric(self, image):
        """
        Calculate sharpness using Laplacian variance
        
        Args:
            image: Input image
        
        Returns:
            Sharpness score (0-1 scale)
        """
        # Apply Laplacian to detect edges
        laplacian = cv2.Laplacian(image, cv2.CV_64F)
        
        # Variance of Laplacian = sharpness measure
        sharpness = np.var(laplacian)
        
        # Normalize (empirical max around 0.5 for normalized images)
        normalized = min(sharpness * 2, 1.0)
        
        return float(normalized)
    
    def snr_db(self, image):
        """
        Calculate Signal-to-Noise Ratio in dB
        
        Args:
            image: Input image
        
        Returns:
            SNR in dB
        """
        # Estimate signal as mean, noise as std
        mean_signal = np.mean(image)
        std_noise = np.std(image)
        
        if std_noise == 0:
            return float('inf')
        
        snr = 20 * np.log10(mean_signal / std_noise)
        
        # Clip to reasonable range
        return float(np.clip(snr, 0, 40))
    
    def brisque_score(self, image):
        """
        Calculate BRISQUE quality score (lower is better)
        
        Args:
            image: Input image (uint8)
        
        Returns:
            BRISQUE score (0-100)
        """
        try:
            # Simple approximation if skimage not available
            # Just use noise + blur combination
            noise = self.estimate_noise(image.astype(np.float32)/255.0)
            blur = 1 - self.sharpness_metric(image.astype(np.float32)/255.0)
            
            # Rough BRISQUE approximation (0-100)
            brisque = (noise * 50 + blur * 50)
            return float(brisque)
        except:
            return 50.0  # Default
    
    def entropy(self, image):
        """
        Calculate image entropy (information content)
        
        Args:
            image: Input image
        
        Returns:
            Entropy value
        """
        # Calculate histogram
        hist = cv2.calcHist([image.astype(np.float32)], [0], None, [256], [0, 1])
        hist = hist / hist.sum()
        
        # Calculate entropy
        entropy = -np.sum(hist * np.log2(hist + 1e-7))
        
        return float(entropy)
    
    def get_quality_rating(self, metrics):
        """
        Get overall quality rating based on metrics
        
        Args:
            metrics: Dictionary of metrics
        
        Returns:
            Rating string and color
        """
        # Weighted score
        score = (
            (1 - metrics['noise']) * 0.3 +
            metrics['contrast'] * 0.3 +
            metrics['sharpness'] * 0.2 +
            (metrics['snr'] / 40) * 0.2
        )
        
        if score > 0.8:
            return "EXCELLENT", "green"
        elif score > 0.6:
            return "GOOD", "lightgreen"
        elif score > 0.4:
            return "FAIR", "orange"
        elif score > 0.2:
            return "POOR", "red"
        else:
            return "UNACCEPTABLE", "darkred"
    
    def print_report(self, metrics):
        """
        Print formatted quality report
        
        Args:
            metrics: Dictionary of metrics
        """
        print("\n" + "="*50)
        print("IMAGE QUALITY REPORT")
        print("="*50)
        
        # Quality rating
        rating, color = self.get_quality_rating(metrics)
        print(f"Overall Quality: {rating}")
        
        print("-"*50)
        print(f"Noise:      {metrics['noise']:.3f}  {'⬆️' if metrics['noise'] < 0.1 else '⬇️'}")
        print(f"Contrast:   {metrics['contrast']:.3f}  {'⬆️' if metrics['contrast'] > 0.5 else '⬇️'}")
        print(f"Sharpness:  {metrics['sharpness']:.3f}  {'⬆️' if metrics['sharpness'] > 0.5 else '⬇️'}")
        print(f"SNR (dB):   {metrics['snr']:.1f}  {'⬆️' if metrics['snr'] > 15 else '⬇️'}")
        print(f"Entropy:    {metrics['entropy']:.2f}")
        print("="*50)
        
        # Recommendations
        print("\nRECOMMENDATIONS:")
        if metrics['noise'] > 0.12:
            print("• High noise detected - apply denoising")
        if metrics['contrast'] < 0.45:
            print("• Low contrast - apply CLAHE enhancement")
        if metrics['sharpness'] < 0.5:
            print("• Image blurry - apply sharpening")
        if metrics['snr'] < 15:
            print("• Poor SNR - enhancement recommended")

# Test the module
if __name__ == "__main__":
    print("Testing QualityMetrics...")
    
    # Create sample image
    test_img = np.random.rand(512, 512).astype(np.float32)
    
    # Calculate metrics
    qm = QualityMetrics()
    metrics = qm.calculate_all(test_img)
    
    print("\n✅ Metrics calculated:")
    for key, value in metrics.items():
        print(f"   {key}: {value:.3f}")
    
    qm.print_report(metrics)