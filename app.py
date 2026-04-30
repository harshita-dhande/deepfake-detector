import gradio as gr
import torch
import numpy as np
from PIL import Image
from pytorch_grad_cam import GradCAM
from pytorch_grad_cam.utils.image import show_cam_on_image
from src.model import DeepfakeDetector
from src.dataset import get_transforms

device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
model = DeepfakeDetector().to(device)

weights_path = input("Enter the path to your saved model weights (e.g., best_model.pth): ")

try:
    checkpoint = torch.load(weights_path, map_location=device)
    model.load_state_dict(checkpoint['model_state_dict'])
except FileNotFoundError:
    pass

model.eval()

_, test_transforms = get_transforms()
target_layers = [model.backbone.conv_head]
cam = GradCAM(model=model, target_layers=target_layers)

def unnormalize(tensor):
    mean = np.array([0.485, 0.456, 0.406])
    std = np.array([0.229, 0.224, 0.225])
    img = tensor.cpu().numpy().transpose(1, 2, 0)
    img = std * img + mean
    return np.clip(img, 0, 1)

def predict_and_visualize(image):
    if image is None:
        return {"Error": 0.0}, None

    img_tensor = test_transforms(image).unsqueeze(0).to(device)

    with torch.no_grad():
        logit = model(img_tensor).squeeze()
        prob = torch.sigmoid(logit).item()

    confidence_fake = prob
    confidence_real = 1.0 - prob
    label_dict = {"Fake AI": confidence_fake, "Real Human": confidence_real}

    grayscale_cam = cam(input_tensor=img_tensor, targets=None)[0]
    img_rgb = unnormalize(img_tensor[0])
    visualization = show_cam_on_image(img_rgb, grayscale_cam, use_rgb=True)

    return label_dict, visualization

custom_theme = gr.themes.Monochrome(
    font=[gr.themes.GoogleFont("Courier New"), "monospace"],
    primary_hue="gray",
    secondary_hue="gray",
)

demo = gr.Interface(
    fn=predict_and_visualize,
    inputs=gr.Image(type="pil", label="Target Subject"),
    outputs=[
        gr.Label(num_top_classes=2, label="Detection Confidence"),
        gr.Image(type="numpy", label="Attention Heatmap (Grad-CAM)")
    ],
    title="Deepfake Detection Terminal",
    description="Upload visual data for inference. The system will output binary classification probabilities alongside a spatial heatmap indicating the specific pixel clusters driving the decision.",
    flagging_mode="never"  # <-- Updated for Gradio 6.0
)

if __name__ == "__main__":
    demo.launch(theme=custom_theme)  # <-- Theme moved down here for Gradio 6.0