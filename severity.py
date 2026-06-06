"""
Severity Score Calculator for Chest X-Rays
Calculates percentage of lung involvement based on heatmap activation
"""

import numpy as np
import cv2

class SeverityCalculator:
    def __init__(self):
        self.severity_levels = {
            'Mild': (0, 10),
            'Moderate': (10, 30),
            'Severe': (30, 100)
        }
    
    def calculate_severity(self, heatmap, lung_mask=None):
        """
        Calculate severity percentage from Grad-CAM heatmap
        
        Args:
            heatmap: Grad-CAM heatmap (2D array, values 0-1)
            lung_mask: Optional binary mask of lung region
        
        Returns:
            severity_percent: float (0-100)
            severity_level: string ('Mild', 'Moderate', 'Severe')
        """
        if lung_mask is not None:
            # Apply lung mask
            heatmap_masked = heatmap * lung_mask
            total_area = np.sum(lung_mask)
        else:
            heatmap_masked = heatmap
            total_area = heatmap.size
        
        # Calculate activation above threshold
        threshold = 0.5  # Only consider high activation areas
        activated_area = np.sum(heatmap_masked > threshold)
        
        # Calculate percentage
        if total_area > 0:
            severity_percent = (activated_area / total_area) * 100
        else:
            severity_percent = 0
        
        # Determine level
        for level, (min_val, max_val) in self.severity_levels.items():
            if min_val <= severity_percent < max_val:
                severity_level = level
                break
        else:
            severity_level = 'Severe' if severity_percent >= 30 else 'Mild'
        
        return round(severity_percent, 1), severity_level
    
    def get_severity_color(self, severity_level):
        """Return color for severity level"""
        colors = {
            'Mild': '#10b981',     # Green
            'Moderate': '#f59e0b',  # Orange
            'Severe': '#ef4444'     # Red
        }
        return colors.get(severity_level, '#64748b')
    
    def get_severity_description(self, severity_level, severity_percent):
        """Generate clinical description based on severity"""
        descriptions = {
            'Mild': f"Minimal lung involvement ({severity_percent}%). Suggests early or mild disease.",
            'Moderate': f"Moderate lung involvement ({severity_percent}%). Active disease likely.",
            'Severe': f"Extensive lung involvement ({severity_percent}%). Severe disease, requires immediate attention."
        }
        return descriptions.get(severity_level, "Severity assessment available.")