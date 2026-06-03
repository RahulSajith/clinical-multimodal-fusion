import os
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from src.dataset import MultimodalClinicalDataset
from src.model import MultimodalClinicalFusionNet

def main():
    # 1. Configuration Paths (Pristine Absolute Directory Setup)
    MODEL_DIR = r"C:\Users\rahul\clinical-multimodal-fusion\models"
    SAVE_PATH = os.path.join(MODEL_DIR, "multimodal_fusion_model.pth")
    
    # 2. Hardware Acceleration Check
    DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[Device Status] Training pipeline active on: {DEVICE}")
    if DEVICE.type == 'cuda':
        print(f"Hardware Allocation: {torch.cuda.get_device_name(0)}")

    # 3. Data Loaders Setup
    print("\n[Data Pipeline] Synthesizing and staging data loaders...")
    train_dataset = MultimodalClinicalDataset(split='train')
    train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True)
    
    val_dataset = MultimodalClinicalDataset(split='val')
    val_loader = DataLoader(val_dataset, batch_size=32, shuffle=False)

    # 4. Initialize Network, Optimizer, and Loss
    model = MultimodalClinicalFusionNet(num_tabular_features=4, num_classes=2).to(DEVICE)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.001, weight_decay=1e-4)
    criterion = nn.CrossEntropyLoss()

    # 5. Multimodal Optimization Loop
    epochs = 5
    print(f"\n[Execution] Training Multimodal Fusion Network for {epochs} epochs...")
    
    for epoch in range(epochs):
        model.train()
        running_loss = 0.0
        correct_train = 0
        total_train = 0
        
        # Unpack BOTH structural streams simultaneously from the loader
        for images, tabulars, labels in train_loader:
            images = images.to(DEVICE)
            tabulars = tabulars.to(DEVICE)
            labels = labels.to(DEVICE)
            
            optimizer.zero_grad()
            
            # Forward pass feeds both tokens into the dual-tower model
            logits = model(images, tabulars)
            loss = criterion(logits, labels)
            
            loss.backward()
            optimizer.step()
            
            running_loss += loss.item() * images.size(0)
            _, predicted = logits.max(1)
            total_train += labels.size(0)
            correct_train += predicted.eq(labels).sum().item()
            
        train_loss = running_loss / len(train_loader.dataset)
        train_acc = (correct_train / total_train) * 100
        
        # Validation evaluation phase
        model.eval()
        correct_val = 0
        total_val = 0
        with torch.no_grad():
            for images, tabulars, labels in val_loader:
                images, tabulars, labels = images.to(DEVICE), tabulars.to(DEVICE), labels.to(DEVICE)
                logits = model(images, tabulars)
                _, predicted = logits.max(1)
                total_val += labels.size(0)
                correct_val += predicted.eq(labels).sum().item()
                
        val_acc = (correct_val / total_val) * 100
        print(f"Epoch [{epoch+1}/{epochs}] -> Train Loss: {train_loss:.4f} | Train Acc: {train_acc:.2f}% | Val Acc: {val_acc:.2f}%")

    # 6. Save the Joint Network Weights
    os.makedirs(MODEL_DIR, exist_ok=True)
    torch.save(model.state_dict(), SAVE_PATH)
    print(f"\n[SUCCESS] Multimodal fusion weights successfully saved to:\n{SAVE_PATH}")

if __name__ == '__main__':
    main()