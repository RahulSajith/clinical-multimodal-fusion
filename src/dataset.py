import os
import torch
import numpy as np
import pandas as pd
from torch.utils.data import Dataset

class MultimodalClinicalDataset(Dataset):
    def __init__(self, split='train', num_samples=None):
        self.split = split
        # Set clean sample sizes
        self.num_samples = 1000 if split == 'train' else 250 if num_samples is None else num_samples
        
        # Define clean clinical tabular feature column definitions
        self.feature_cols = ['age', 'systolic_bp', 'd_dimer_biomarker', 'smoking_history']
        
        # Initialize and synthesize data streams
        self.tabular_data, self.labels = self._generate_synthetic_ehr()
        self.image_tensors = self._generate_synthetic_images()

    def _generate_synthetic_ehr(self):
        """Generates realistic clinical patient records matching labels."""
        np.random.seed(42 if self.split == 'train' else 100)
        
        # Base distributions for clinical markers
        age = np.random.randint(20, 85, size=self.num_samples)
        systolic_bp = np.random.randint(100, 180, size=self.num_samples)
        d_dimer = np.random.uniform(100, 1500, size=self.num_samples) # Clotting biomarker
        smoking = np.random.choice([0, 1], size=self.num_samples, p=[0.6, 0.4])
        
        # Normalize continuous features cleanly for the Neural Network (Mean=0, Var=1)
        age_norm = (age - 50) / 15.0
        bp_norm = (systolic_bp - 130) / 20.0
        d_dimer_norm = (d_dimer - 500) / 300.0
        
        # Compile normalized matrix
        tabular_matrix = np.stack([age_norm, bp_norm, d_dimer_norm, smoking], axis=1).astype(np.float32)
        
        # Compute ground-truth labels using cross-modal interactions
        # If markers are high, risk scales up significantly
        risk_score = (age_norm * 0.5) + (bp_norm * 0.8) + (d_dimer_norm * 1.5) + (smoking * 1.0)
        labels = (risk_score > 1.2).astype(np.int64)
        
        return tabular_matrix, labels

    def _generate_synthetic_images(self):
        """Generates corresponding synthetic clinical image profiles."""
        np.random.seed(42 if self.split == 'train' else 100)
        
        # Initialize a blank batch of single-channel scans (1, 64, 64)
        images = np.random.randn(self.num_samples, 1, 64, 64) * 0.2
        
        # Add localized biological structures/anomalies linked to the patient risk label
        for i in range(self.num_samples):
            # Base structural anatomy ring
            xx, yy = np.ogrid[-32:32, -32:32]
            mask = (xx**2 + yy**2 < 20**2) & (xx**2 + yy**2 > 15**2)
            images[i, 0, mask] += 0.5
            
            # If the patient has a critical label, inject a targeted pathological lesion/blockage
            if self.labels[i] == 1:
                # Localized biological opacity cluster
                lesion_mask = (xx - 5)**2 + (yy - 5)**2 < 6**2
                images[i, 0, lesion_mask] += 1.2
                
        return torch.tensor(images, dtype=torch.float32)

    def __len__(self):
        return self.num_samples

    def __getitem__(self, idx):
        # Return both individual data streams and their combined joint target label
        image = self.image_tensors[idx]
        tabular = torch.tensor(self.tabular_data[idx], dtype=torch.float32)
        label = torch.tensor(self.labels[idx], dtype=torch.long)
        
        return image, tabular, label