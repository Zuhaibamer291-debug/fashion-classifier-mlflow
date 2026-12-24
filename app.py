import os
import urllib.request
import streamlit as st
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import transforms, models
from PIL import Image

MODEL_URL = "https://github.com/Zuhaibamer291-debug/fashion-classifier-mlflow/releases/download/v1.0/best_fashion_resnet18.pth"
MODEL_PATH = "best_fashion_resnet18.pth"

TARGET_CLASSES = [
    "Tshirts", "Shirts", "Jeans", "Trousers", "Casual Shoes",
    "Sports Shoes", "Sandals", "Dresses", "Jackets", "Bags"
]

def build_model(num_classes, dropout=0.3):
    model = models.resnet18(weights=None)
    in_features = model.fc.in_features
    model.fc = nn.Sequential(
        nn.Dropout(dropout),
        nn.Linear(in_features, num_classes)
    )
    return model

@st.cache_resource
def load_model():
    if not os.path.exists(MODEL_PATH):
        with st.spinner("Downloading model weights..."):
            urllib.request.urlretrieve(MODEL_URL, MODEL_PATH)
    model = build_model(len(TARGET_CLASSES))
    model.load_state_dict(torch.load(MODEL_PATH, map_location="cpu"))
    model.eval()
    return model

val_transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
])

st.set_page_config(page_title="Fashion Classifier", page_icon="👟")
st.title("👟 Fashion & Clothing Classifier (ResNet18)")
st.write("Upload any real-world clothing or footwear photo to classify it.")

uploaded_file = st.file_uploader("Choose an image...", type=["jpg", "jpeg", "png", "webp"])

if uploaded_file is not None:
    image = Image.open(uploaded_file).convert("RGB")
    st.image(image, caption="Uploaded Image", use_container_width=True)

    model = load_model()
    x = val_transform(image).unsqueeze(0)

    with torch.no_grad():
        probs = F.softmax(model(x), dim=1)[0]
        top3_prob, top3_idx = torch.topk(probs, 3)

    st.subheader("Top 3 Predictions")
    for prob, idx in zip(top3_prob, top3_idx):
        label = TARGET_CLASSES[idx.item()]
        score = prob.item()
        st.write(f"**{label}** — {score * 100:.1f}%")
        st.progress(float(score))
