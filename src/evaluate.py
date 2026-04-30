import torch
from torch.utils.data import DataLoader
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score
from dataset import DeepfakeDataset, get_transforms
from model import DeepfakeDetector

def main():
    data_dir = input("Enter the relative path to your test data (e.g., ../data/test): ")
    weights_path = input("Enter the path to your saved model weights (e.g., model_weights.pth): ")
    batch_size = int(input("Enter batch size for evaluation (e.g., 32): "))

    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    print(f"Using device: {device}")

    _, test_transforms = get_transforms()
    test_dataset = DeepfakeDataset(root_dir=data_dir, transform=test_transforms)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)

    model = DeepfakeDetector().to(device)
    model.load_state_dict(torch.load(weights_path, map_location=device))
    model.eval()

    all_preds = []
    all_labels = []
    all_probs = []

    with torch.no_grad():
        for imgs, labels in test_loader:
            imgs = imgs.to(device)
            labels = labels.float().to(device)

            outputs = model(imgs).squeeze()
            probs = torch.sigmoid(outputs)
            preds = (probs > 0.5).float()

            all_probs.extend(probs.cpu().numpy())
            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())

    print("\n--- Evaluation Results ---")
    print("\nClassification Report:\n")
    print(classification_report(all_labels, all_preds, target_names=['Real', 'Fake']))
    
    print("\nConfusion Matrix:\n")
    print(confusion_matrix(all_labels, all_preds))
    
    print(f"\nAUC-ROC Score: {roc_auc_score(all_labels, all_probs):.4f}")

if __name__ == "__main__":
    main()