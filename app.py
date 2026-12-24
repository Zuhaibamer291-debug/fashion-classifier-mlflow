import os
import urllib.request
import streamlit as st
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import transforms, models
from PIL import Image
from transformers import CLIPProcessor, CLIPModel

# --- Config ---
MODEL_URL = "https://github.com/Zuhaibamer291-debug/fashion-classifier-mlflow/releases/download/v2.0/best_fashion_resnet50.pth"
MODEL_PATH = "best_fashion_resnet50.pth"

# Exact sorted class order from your ResNet50 training script
RESNET_CLASSES = [
    "Bag", "Dress", "Jacket", "Jeans", "Sandal", "Shirt", "Shoes", "T-shirt"
]

CLIP_CLASSES = [
    "a photo of a t-shirt or top",
    "a photo of trousers or pants",
    "a photo of a pullover or sweater",
    "a photo of a dress",
    "a photo of a coat or jacket",
    "a photo of a sandal",
    "a photo of a shirt",
    "a photo of sneakers or shoes",
    "a photo of a bag or backpack",
    "a photo of ankle boots or boots",
]

CLIP_LABELS = [
    "T-shirt / Top", "Trouser", "Pullover", "Dress", "Coat and Jacket",
    "Sandal", "Shirt", "Sneaker", "Bag", "Ankle boot"
]

# --- Model 1: Your Trained ResNet50 ---
def build_resnet50(num_classes, dropout=0.3):
    model = models.resnet50(weights=None)
    in_features = model.fc.in_features
    model.fc = nn.Sequential(
        nn.Dropout(dropout),
        nn.Linear(in_features, num_classes)
    )
    return model

@st.cache_resource
def load_resnet50():
    if not os.path.exists(MODEL_PATH):
        with st.spinner("Downloading ResNet50 model weights..."):
            urllib.request.urlretrieve(MODEL_URL, MODEL_PATH)
    model = build_resnet50(len(RESNET_CLASSES))
    model.load_state_dict(torch.load(MODEL_PATH, map_location="cpu"))
    model.eval()
    return model

resnet_transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
])

# --- Model 2: Pretrained FashionCLIP ---
@st.cache_resource
def load_clip():
    model_id = "patrickjohncyh/fashion-clip"
    model = CLIPModel.from_pretrained(model_id)
    processor = CLIPProcessor.from_pretrained(model_id)
    model.eval()
    return model, processor

# --- Web App UI ---
st.set_page_config(page_title="Fashion Classifier", page_icon="👕")
st.title("👕 Fashion & Clothing Classifier")
st.write("Upload any real-world clothing or footwear photo.")

model_choice = st.selectbox(
    "Choose which model to use:",
    ["ResNet50 (Trained by Us)", "FashionCLIP (Pretrained)"]
)

uploaded_file = st.file_uploader("Choose an image...", type=["jpg", "jpeg", "png", "webp"])

if uploaded_file is not None:
    image = Image.open(uploaded_file).convert("RGB")
    st.image(image, caption="Uploaded Image", use_container_width=True)

    if model_choice == "FashionCLIP (Pretrained)":
        model, processor = load_clip()
        inputs = processor(text=CLIP_CLASSES, images=image, return_tensors="pt", padding=True)
        with torch.no_grad():
            outputs = model(**inputs)
            probs = outputs.logits_per_image.softmax(dim=1)[0]
            top3_prob, top3_idx = torch.topk(probs, 3)
        labels = CLIP_LABELS
    else:
        model = load_resnet50()
        x = resnet_transform(image).unsqueeze(0)
        with torch.no_grad():
            probs = F.softmax(model(x), dim=1)[0]
            top3_prob, top3_idx = torch.topk(probs, 3)
        labels = RESNET_CLASSES

    st.subheader(f"Top 3 Predictions ({model_choice})")
    for prob, idx in zip(top3_prob, top3_idx):
        st.write(f"**{labels[idx.item()]}** — {prob.item() * 100:.1f}%")
        st.progress(float(prob.item()))
