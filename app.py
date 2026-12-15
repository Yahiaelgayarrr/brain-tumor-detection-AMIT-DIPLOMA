"""Brain Tumor Detection – Gradio web app.

Upload a brain MRI image and the CNN trained in brain_tumor_detection.ipynb
predicts one of 4 classes: glioma, meningioma, no_tumor, pituitary.

Run locally:   .venv\\Scripts\\python.exe app.py
"""
import os
import urllib.request

import gradio as gr
import numpy as np
import torch
import torch.nn as nn
from PIL import Image

CLASS_NAMES = ["glioma", "meningioma", "no_tumor", "pituitary"]
IMG_SIZE = 128
MODEL_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "models", "brain_tumor_cnn.pth")
MODEL_URL = ("https://github.com/Yahiaelgayarrr/brain-tumor-detection-AMIT-DIPLOMA"
             "/raw/main/models/brain_tumor_cnn.pth")

# if the trained model is not next to this file (e.g. on Hugging Face Spaces), download it from GitHub
if not os.path.exists(MODEL_PATH):
    os.makedirs(os.path.dirname(MODEL_PATH), exist_ok=True)
    urllib.request.urlretrieve(MODEL_URL, MODEL_PATH)


# same model structure as in the notebook
class BrainTumorCNN(nn.Module):
    def __init__(self, num_classes=4):
        super().__init__()

        def block(in_ch, out_ch):
            return nn.Sequential(
                nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1, bias=False),
                nn.BatchNorm2d(out_ch),
                nn.ReLU(inplace=True),
                nn.Conv2d(out_ch, out_ch, kernel_size=3, padding=1, bias=False),
                nn.BatchNorm2d(out_ch),
                nn.ReLU(inplace=True),
                nn.MaxPool2d(2),
            )

        self.features = nn.Sequential(block(1, 32), block(32, 64), block(64, 128), block(128, 256))
        self.classifier = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Dropout(0.5),
            nn.Linear(256, 128),
            nn.ReLU(inplace=True),
            nn.Dropout(0.3),
            nn.Linear(128, num_classes),
        )

    def forward(self, x):
        return self.classifier(self.features(x))


model = BrainTumorCNN(len(CLASS_NAMES))
model.load_state_dict(torch.load(MODEL_PATH, map_location="cpu"))
model.eval()


def preprocess(image):
    # same steps as the notebook: grayscale -> 128x128 -> scale to -1..1
    img = image.convert("L").resize((IMG_SIZE, IMG_SIZE))
    x = torch.from_numpy(np.array(img, dtype=np.float32) / 255.0)
    x = (x - 0.5) / 0.5
    return x.unsqueeze(0).unsqueeze(0)          # shape: 1 x 1 x 128 x 128


def predict(image):
    if image is None:
        return None
    with torch.no_grad():
        probs = torch.softmax(model(preprocess(image)), dim=1)[0].numpy()
    return {name.replace("_", " ").title(): float(p) for name, p in zip(CLASS_NAMES, probs)}


demo = gr.Interface(
    fn=predict,
    inputs=gr.Image(type="pil", label="Upload a brain MRI image"),
    outputs=gr.Label(num_top_classes=4, label="Prediction"),
    title="🧠 Brain Tumor Detection from MRI",
    description=(
        "Upload a brain MRI slice and the CNN predicts the tumor type: "
        "**Glioma**, **Meningioma**, **Pituitary** or **No Tumor**.  \n"
        "AMIT AI & Data Science Diploma – graduation project. "
        "For learning purposes only, not a medical diagnosis tool."
    ),
    flagging_mode="never",
)

if __name__ == "__main__":
    demo.launch()
