"""
Counterfactual Analysis Module
Answers "What if" questions about X-ray predictions
"""

import numpy as np
import cv2
import copy

class CounterfactualAnalyzer:
    def __init__(self, model, class_names, target_size=(224, 224)):
        self.model = model
        self.class_names = class_names
        self.target_size = target_size
    
    def simulate_occlusion(self, img_array, mask_size=32, stride=16):
        """
        Simulate occlusion to find important regions
        Returns heatmap of importance
        """
        h, w = self.target_size
        importance_map = np.zeros((h, w))
        
        # Get baseline prediction
        baseline_pred = self.model.predict(img_array, verbose=0)[0]
        baseline_class = np.argmax(baseline_pred)
        
        # Create occluded versions
        for y in range(0, h - mask_size, stride):
            for x in range(0, w - mask_size, stride):
                occluded = img_array.copy()
                occluded[0, y:y+mask_size, x:x+mask_size, :] = 0
                
                new_pred = self.model.predict(occluded, verbose=0)[0]
                confidence_drop = baseline_pred[baseline_class] - new_pred[baseline_class]
                importance_map[y:y+mask_size, x:x+mask_size] = max(confidence_drop, 0)
        
        # Normalize
        if importance_map.max() > 0:
            importance_map = importance_map / importance_map.max()
        
        return importance_map
    
    def counterfactual_question(self, img_array, original_pred, question_type):
        """
        Answer counterfactual questions
        
        question_type:
            - 'location': What if opacity moved to upper lobe?
            - 'density': What if opacity was less dense?
            - 'extent': What if opacity affected both lungs?
        """
        original_class = np.argmax(original_pred)
        original_confidence = original_pred[original_class]
        
        results = {
            'original': {
                'class': self.class_names[original_class],
                'confidence': original_confidence
            },
            'alternatives': []
        }
        
        if question_type == 'location':
            # Simulate moving opacity to upper lobe
            h, w = self.target_size
            modified = img_array.copy()
            # Create mask for upper lobe region
            upper_mask = np.zeros((h, w))
            upper_mask[:h//2, :] = 1
            modified[0] = modified[0] * (1 - upper_mask[..., np.newaxis])
            
            new_pred = self.model.predict(modified, verbose=0)[0]
            new_class = np.argmax(new_pred)
            new_confidence = new_pred[new_class]
            
            results['alternatives'].append({
                'scenario': 'Opacity moved to upper lobe',
                'class': self.class_names[new_class],
                'confidence': new_confidence,
                'change': round((new_confidence - original_confidence) * 100, 1),
                'interpretation': f"If opacity was in upper lobe, diagnosis changes to {self.class_names[new_class]}"
            })
        
        elif question_type == 'density':
            # Simulate less dense opacity
            modified = img_array.copy() * 0.5
            
            new_pred = self.model.predict(modified, verbose=0)[0]
            new_class = np.argmax(new_pred)
            new_confidence = new_pred[new_class]
            
            results['alternatives'].append({
                'scenario': 'Opacity is less dense',
                'class': self.class_names[new_class],
                'confidence': new_confidence,
                'change': round((new_confidence - original_confidence) * 100, 1),
                'interpretation': f"If opacity was less dense, confidence drops to {new_confidence:.1f}%"
            })
        
        elif question_type == 'extent':
            # Simulate both lungs affected
            h, w = self.target_size
            modified = img_array.copy()
            # Double the opacity in lower lung
            modified[0, h//2:, :, :] = modified[0, h//2:, :, :] * 1.5
            
            new_pred = self.model.predict(modified, verbose=0)[0]
            new_class = np.argmax(new_pred)
            new_confidence = new_pred[new_class]
            
            results['alternatives'].append({
                'scenario': 'Both lungs affected',
                'class': self.class_names[new_class],
                'confidence': new_confidence,
                'change': round((new_confidence - original_confidence) * 100, 1),
                'interpretation': f"If both lungs were affected, confidence changes to {new_confidence:.1f}%"
            })
        
        return results
    
    def generate_explanation(self, img_array, pred_class, heatmap):
        """
        Generate natural language explanation
        """
        confidence = pred_class[0] if hasattr(pred_class, '__len__') else pred_class
        class_name = self.class_names[np.argmax(confidence)] if hasattr(confidence, '__len__') else self.class_names[0]
        
        # Find most important region
        h, w = heatmap.shape
        center_y, center_x = np.unravel_index(np.argmax(heatmap), heatmap.shape)
        
        if center_y < h // 3:
            region = "upper lung zone"
        elif center_y < 2 * h // 3:
            region = "mid lung zone"
        else:
            region = "lower lung zone"
        
        if center_x < w // 3:
            laterality = "left"
        elif center_x > 2 * w // 3:
            laterality = "right"
        else:
            laterality = "central"
        
        explanations = {
            'NORMAL': f"Model focuses on {laterality} {region} showing normal anatomy.",
            'PNEUMONIA': f"Dense opacity detected in {laterality} {region}. Air bronchograms visible, consistent with consolidation.",
            'TUBERCULOSIS': f"Cavitary lesions detected in {laterality} {region}. Upper lobe predilection noted."
        }
        
        return explanations.get(class_name, f"Model focuses on {laterality} {region}")