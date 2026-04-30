import os
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
import wandb
from dataset import DeepfakeDataset, get_transforms
from model import DeepfakeDetector

def main():
    data_dir = input("Enter the relative path to your data (e.g., ../data): ")
    batch_size = int(input("Enter batch size (e.g., 32): "))
    epochs = int(input("Enter number of epochs (e.g., 15): "))
    save_path = input("Enter filename to save the best model (e.g., best_model.pth): ")
    wandb_mode = input("Enter wandb mode (online/offline) [offline recommended for zero egress]: ")

    os.environ["WANDB_MODE"] = wandb_mode if wandb_mode else "offline"

    wandb.init(
        project="deepfake-detector",
        config={
            "batch_size": batch_size,
            "epochs": epochs,
            "learning_rate": 1e-4,
            "architecture": "EfficientNet-B0"
        }
    )

    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    print(f"Using device: {device}")

    train_transforms, test_transforms = get_transforms()
    
    train_dataset = DeepfakeDataset(root_dir=f"{data_dir}/train", transform=train_transforms)
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    
    val_dataset = DeepfakeDataset(root_dir=f"{data_dir}/valid", transform=test_transforms)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)

    model = DeepfakeDetector().to(device)
    
    wandb.watch(model, log="all", log_freq=10)

    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4, weight_decay=1e-2)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    criterion = nn.BCEWithLogitsLoss()

    best_val_loss = float('inf')

    for epoch in range(epochs):
        model.train()
        running_train_loss = 0.0
        
        for imgs, labels in train_loader:
            imgs = imgs.to(device)
            labels = labels.float().to(device)
            
            optimizer.zero_grad()
            outputs = model(imgs).squeeze()
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
            
            running_train_loss += loss.item()
            
        model.eval()
        running_val_loss = 0.0
        correct_preds = 0
        total_preds = 0
        
        with torch.no_grad():
            for imgs, labels in val_loader:
                imgs = imgs.to(device)
                labels = labels.float().to(device)
                
                outputs = model(imgs).squeeze()
                loss = criterion(outputs, labels)
                running_val_loss += loss.item()
                
                probs = torch.sigmoid(outputs)
                preds = (probs > 0.5).float()
                correct_preds += (preds == labels).sum().item()
                total_preds += labels.size(0)
                
        epoch_train_loss = running_train_loss / len(train_loader)
        epoch_val_loss = running_val_loss / len(val_loader)
        val_acc = correct_preds / total_preds
        
        print(f"Epoch {epoch+1}/{epochs} - Train Loss: {epoch_train_loss:.4f} | Val Loss: {epoch_val_loss:.4f} | Val Acc: {val_acc:.4f}")
        
        wandb.log({
            "epoch": epoch + 1,
            "train_loss": epoch_train_loss,
            "val_loss": epoch_val_loss,
            "val_accuracy": val_acc,
            "learning_rate": optimizer.param_groups[0]['lr']
        })
        
        if epoch_val_loss < best_val_loss:
            best_val_loss = epoch_val_loss
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'val_loss': epoch_val_loss,
                'val_acc': val_acc,
            }, save_path)
            print(f"*** New best model saved to {save_path} ***")
            
        scheduler.step()

    wandb.finish()

if __name__ == "__main__":
    main()