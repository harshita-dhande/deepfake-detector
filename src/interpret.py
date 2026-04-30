import torch
import numpy as np
import matplotlib.pyplot as plt
from torch.utils.data import DataLoader
from pytorch_grad_cam import GradCAM
from pytorch_grad_cam.utils.image import show_cam_on_image
from dataset import DeepfakeDataset, get_transforms
from model import DeepfakeDetector

def unnormalize(tensor):
    """Reverses the ImageNet normalization to display the image normally."""
    mean = np.array([0.485, 0.456, 0.406])
    std = np.array([0.229, 0.224, 0.225])
    img = tensor.cpu().numpy().transpose(1, 2, 0)
    img = std * img + mean
    return np.clip(img, 0, 1)

def main():
    data_dir = input("Enter the relative path to your test data (e.g., ../data/test): ")
    weights_path = input("Enter the path to your saved model weights (e.g., best_model.pth): ")

    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    print(f"Using device: {device}")

    # 1. Load Data and Model
    _, test_transforms = get_transforms()
    test_dataset = DeepfakeDataset(root_dir=data_dir, transform=test_transforms)
    
    model = DeepfakeDetector().to(device)
    checkpoint = torch.load(weights_path, map_location=device)
    model.load_state_dict(checkpoint['model_state_dict'])
    model.eval()

    # 2. Setup Grad-CAM
    # We target the final convolutional blocks of EfficientNet-B0
    target_layers = [model.backbone.conv_head]
    cam = GradCAM(model=model, target_layers=target_layers)

    # 3. Find 3 Real and 3 Fake images
    real_indices = [i for i, label in enumerate(test_dataset.labels) if label == 0][:3]
    fake_indices = [i for i, label in enumerate(test_dataset.labels) if label == 1][:3]
    selected_indices = real_indices + fake_indices

    # 4. Generate the Visual Grid
    fig, axes = plt.subplots(2, 3, figsize=(15, 10))
    fig.suptitle('Grad-CAM: Where is the model looking?', fontsize=16)

    for idx, ax in zip(selected_indices, axes.flatten()):
        img_tensor, label = test_dataset[idx]
        input_tensor = img_tensor.unsqueeze(0).to(device) # Add batch dimension
        
        # Get the AI's prediction
        with torch.no_grad():
            output = model(input_tensor).squeeze()
            prob = torch.sigmoid(output).item()
            pred_label = "Fake" if prob > 0.5 else "Real"
            true_label = "Fake" if label == 1 else "Real"

        # Generate the Heatmap
        grayscale_cam = cam(input_tensor=input_tensor, targets=None)[0]
        
        # Un-normalize the original image to combine them
        img_rgb = unnormalize(img_tensor)
        visualization = show_cam_on_image(img_rgb, grayscale_cam, use_rgb=True)

        # Plotting
        ax.imshow(visualization)
        color = 'green' if pred_label == true_label else 'red'
        ax.set_title(f"True: {true_label} | Pred: {pred_label}\nConfidence: {prob:.2f}", color=color)
        ax.axis('off')

    plt.tight_layout()
    plt.savefig('gradcam_results.png', bbox_inches='tight')
    print("Success! Saved visualization to 'gradcam_results.png'")

if __name__ == "__main__":
    main()