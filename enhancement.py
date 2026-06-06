"""
Image Enhancement Module for Chest X-Rays
Adaptive enhancement based on image quality metrics
"""

import cv2
import numpy as np

class ImageEnhancer:
    def __init__(self):
        self.quality_thresholds = {
            'noise': 0.12,
            'contrast': 0.45,
            'sharpness': 0.5,
            'snr': 15
        }
    
    def enhance_image(self, image, quality_metrics=None):
        """
        Apply adaptive enhancement based on quality metrics
        
        Args:
            image: Input image (grayscale or RGB)
            quality_metrics: Dict with noise, contrast, sharpness, snr
        
        Returns:
            enhanced_image: Processed image
            applied_filters: List of filters applied
        """
        if image is None:
            return None, []
        
        applied_filters = []
        enhanced = image.copy()
        
        # Convert to grayscale if needed
        if len(enhanced.shape) == 3:
            enhanced_gray = cv2.cvtColor(enhanced, cv2.COLOR_RGB2GRAY)
        else:
            enhanced_gray = enhanced
        
        # Calculate quality metrics if not provided
        if quality_metrics is None:
            quality_metrics = self.calculate_quality(enhanced_gray)
        
        # 1. Denoise if noise is high
        if quality_metrics.get('noise', 0) > self.quality_thresholds['noise']:
            enhanced_gray = cv2.medianBlur(enhanced_gray, 3)
            applied_filters.append('denoise')
        
        # 2. Enhance contrast if low
        if quality_metrics.get('contrast', 0) < self.quality_thresholds['contrast']:
            clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8,8))
            enhanced_gray = clahe.apply(enhanced_gray)
            applied_filters.append('contrast')
        
        # 3. Sharpen if blurry
        if quality_metrics.get('sharpness', 0) < self.quality_thresholds['sharpness']:
            kernel = np.array([[-1,-1,-1], [-1,9,-1], [-1,-1,-1]])
            enhanced_gray = cv2.filter2D(enhanced_gray, -1, kernel)
            applied_filters.append('sharpen')
        
        # Convert back to RGB if original was RGB
        if len(enhanced.shape) == 3:
            enhanced = cv2.cvtColor(enhanced_gray, cv2.COLOR_GRAY2RGB)
        else:
            enhanced = enhanced_gray
        
        return enhanced, applied_filters
    
    def calculate_quality(self, image):
        """
        Calculate image quality metrics
        
        Args:
            image: Grayscale image
        
        Returns:
            dict with noise, contrast, sharpness, snr
        """
        # Normalize to 0-1
        if image.max() > 1:
            img_norm = image.astype(np.float32) / 255.0
        else:
            img_norm = image.astype(np.float32)
        
        # Noise estimate (local variance)
        h, w = img_norm.shape
        patches = []
        for i in range(0, h-8, 8):
            for j in range(0, w-8, 8):
                patch = img_norm[i:i+8, j:j+8]
                patches.append(np.var(patch))
        noise = min(np.median(patches) * 4, 1.0)
        
        # Contrast (standard deviation)
        contrast = np.std(img_norm)
        
        # Sharpness (Laplacian variance)
        laplacian = cv2.Laplacian(img_norm, cv2.CV_64F)
        sharpness = min(np.var(laplacian) * 2, 1.0)
        
        # SNR (Signal-to-Noise Ratio)
        mean_signal = np.mean(img_norm)
        std_noise = np.std(img_norm)
        if std_noise > 0:
            snr = 20 * np.log10(mean_signal / std_noise)
            snr = max(0, min(40, snr))
        else:
            snr = 40
        
        return {
            'noise': round(noise, 3),
            'contrast': round(contrast, 3),
            'sharpness': round(sharpness, 3),
            'snr': round(snr, 1)
        }
    
    def compare_enhancement(self, original, enhanced):
        """
        Compare original and enhanced images
        
        Returns:
            dict with improvement metrics
        """
        orig_quality = self.calculate_quality(original)
        enh_quality = self.calculate_quality(enhanced)
        
        improvements = {
            'noise': {
                'before': orig_quality['noise'],
                'after': enh_quality['noise'],
                'change': round(enh_quality['noise'] - orig_quality['noise'], 3),
                'improved': enh_quality['noise'] < orig_quality['noise']
            },
            'contrast': {
                'before': orig_quality['contrast'],
                'after': enh_quality['contrast'],
                'change': round(enh_quality['contrast'] - orig_quality['contrast'], 3),
                'improved': enh_quality['contrast'] > orig_quality['contrast']
            },
            'sharpness': {
                'before': orig_quality['sharpness'],
                'after': enh_quality['sharpness'],
                'change': round(enh_quality['sharpness'] - orig_quality['sharpness'], 3),
                'improved': enh_quality['sharpness'] > orig_quality['sharpness']
            },
            'snr': {
                'before': orig_quality['snr'],
                'after': enh_quality['snr'],
                'change': round(enh_quality['snr'] - orig_quality['snr'], 1),
                'improved': enh_quality['snr'] > orig_quality['snr']
            }
        }
        
        return improvements