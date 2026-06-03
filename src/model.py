import torch
import torch.nn as nn

class MultimodalClinicalFusionNet(nn.Module):
    def __init__(self, num_tabular_features=4, num_classes=2):
        super(MultimodalClinicalFusionNet, self).__init__()
        
        # ─── STREAM 1: IMAGE PROCESSING TOWER (CNN) ───
        self.image_tower = nn.Sequential(
            nn.Conv2d(1, 16, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),  # 64x64 -> 32x32
            nn.Conv2d(16, 32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),  # 32x32 -> 16x16
            nn.Flatten()      # Dimensions: 32 * 16 * 16 = 8192
        )
        
        # ─── STREAM 2: TABULAR EHR PROCESSING TOWER (MLP) ───
        self.tabular_tower = nn.Sequential(
            nn.Linear(num_tabular_features, 32),
            nn.ReLU(),
            nn.Linear(32, 32),
            nn.ReLU()
        )
        
        # ─── FUSION CORE LAYER & JOINT CLASSIFIER ───
        # Combines 8192 image features + 32 tabular features = 8224 combined nodes
        combined_features_dim = (32 * 16 * 16) + 32
        
        self.joint_classifier = nn.Sequential(
            nn.Linear(combined_features_dim, 128),
            nn.ReLU(),
            nn.Dropout(p=0.3),
            nn.Linear(128, num_classes)
        )

    def forward(self, image, tabular):
        # 1. Process individual streams independently
        img_features = self.image_tower(image)
        tab_features = self.tabular_tower(tabular)
        
        # 2. Fuse the features together side-by-side (Concatenation along dimension 1)
        fused_vectors = torch.cat((img_features, tab_features), dim=1)
        
        # 3. Pass the fused medical profile to the joint decision classifier
        logits = self.joint_classifier(fused_vectors)
        return logits