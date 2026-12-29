"""Simple Gradio app to classify Pizza, Steak, or Sushi with 3 PyTorch models."""
from pathlib import Path
from timeit import default_timer as timer

import gradio as gr
import torch
from PIL import Image

from model import CLASS_NAMES, DEVICE, MODEL_NAMES, load_model

# Collect example images from the local examples/ folder
EXAMPLES_DIR = Path(__file__).resolve().parent / "examples"
EXAMPLE_LIST = [[str(path), "EfficientNet-B2"] for path in sorted(EXAMPLES_DIR.glob("*.jpg"))]


def predict(image: Image.Image, model_name: str = "EfficientNet-B2"):
    """Predict class probabilities and inference time for a single image."""
    if image is None:
        return {}, 0.0

    # 1. Start timer and load the selected model + its transforms
    start_time = timer()
    model, transforms = load_model(model_name)

    # 2. Preprocess image: ensure RGB -> apply transforms -> add batch dim [1, C, H, W]
    img_tensor = transforms(image.convert("RGB")).unsqueeze(0).to(DEVICE)

    # 3. Run inference without tracking gradients
    with torch.inference_mode():
        logits = model(img_tensor)
        probs = torch.softmax(logits, dim=1)[0]

    # 4. Build {class_name: probability} dictionary for Gradio's Label output
    pred_labels_and_probs = {
        CLASS_NAMES[i]: float(probs[i]) for i in range(len(CLASS_NAMES))
    }

    # 5. Stop timer and return results
    pred_time = round(timer() - start_time, 4)
    return pred_labels_and_probs, pred_time


# Build the Gradio web interface
demo = gr.Interface(
    fn=predict,
    inputs=[
        gr.Image(type="pil", label="Upload Food Image"),
        gr.Dropdown(choices=MODEL_NAMES, value="EfficientNet-B2", label="Choose Model"),
    ],
    outputs=[
        gr.Label(num_top_classes=3, label="Predictions"),
        gr.Number(label="Prediction Time (s)"),
    ],
    examples=EXAMPLE_LIST,
    title="🍕🥩🍣 FoodVision Mini",
    description="Upload a photo of pizza, steak, or sushi and pick a PyTorch model (EfficientNet-B2, EfficientNet-B0, or ViT-B/16).",
    article="Built with PyTorch, Torchvision, and Gradio.",
)

if __name__ == "__main__":
    demo.launch()
