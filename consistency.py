"""
Diagnostic Consistency Meter
Compares heatmaps before and after enhancement using IoU
"""

import numpy as np
import cv2

class ConsistencyMeter:
    def __init__(self, threshold=0.5):
        self.threshold = threshold
        self.consistency_levels = {
            'Excellent': (0.85, 1.0),
            'Good': (0.70, 0.85),
            'Fair': (0.50, 0.70),
            'Poor': (0.0, 0.50)
        }
    
    def calculate_iou(self, heatmap1, heatmap2):
        """
        Calculate Intersection over Union between two heatmaps
        
        Args:
            heatmap1, heatmap2: 2D arrays of heatmap values (0-1)
        
        Returns:
            iou: float (0-1)
            consistency_level: string
        """
        # Binarize heatmaps
        binary1 = (heatmap1 > self.threshold).astype(np.uint8)
        binary2 = (heatmap2 > self.threshold).astype(np.uint8)
        
        # Calculate intersection and union
        intersection = np.logical_and(binary1, binary2).sum()
        union = np.logical_or(binary1, binary2).sum()
        
        if union == 0:
            iou = 0.0
        else:
            iou = intersection / union
        
        # Determine consistency level
        for level, (min_val, max_val) in self.consistency_levels.items():
            if min_val <= iou <= max_val:
                consistency_level = level
                break
        else:
            consistency_level = 'Poor'
        
        return round(iou, 3), consistency_level
    
    def get_consistency_status(self, iou, consistency_level):
        """Generate clinical recommendation based on consistency"""
        if consistency_level == 'Excellent':
            return "✅ Enhancement preserved diagnostic evidence. High confidence in results."
        elif consistency_level == 'Good':
            return "✅ Enhancement preserved key diagnostic features. Results are reliable."
        elif consistency_level == 'Fair':
            return "⚠️ Moderate consistency. Manual review recommended for critical cases."
        else:
            return "❌ Low consistency. Enhancement may have altered diagnostic evidence. Manual review required."
    
    def get_consistency_color(self, consistency_level):
        """Return color for consistency level"""
        colors = {
            'Excellent': '#10b981',
            'Good': '#3b82f6',
            'Fair': '#f59e0b',
            'Poor': '#ef4444'
        }
        return colors.get(consistency_level, '#64748b')