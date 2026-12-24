import os
import urllib.request

MODEL_URL ="https://github.com/Zuhaibamer291-debug/fashion-classifier-mlflow/releases/download/v1.0/best_fashion_resnet18.pth"
MODEL_PATH = "best_fashion_resnet18.pth"

@st.cache_resource
def load_model():
    if not os.path.exists(MODEL_PATH):
        with st.spinner("Downloading model weights..."):
            urllib.request.urlretrieve(MODEL_URL, MODEL_PATH)
    model = build_model(len(TARGET_CLASSES))
    model.load_state_dict(torch.load(MODEL_PATH, map_location="cpu"))
    model.eval()
    return model
import streamlit as st
import torch
from PIL import Image
from transformers import CLIPProcessor, CLIPModel

CLASSES = [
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

LABELS = [
    "T-shirt / Top", "Trouser", "Pullover", "Dress", "Coat and Jacket",
    "Sandal", "Shirt", "Sneaker", "Bag", "Ankle boot"
]

@st.cache_resource
def load_model():
    model_id = "patrickjohncyh/fashion-clip"
    model = CLIPModel.from_pretrained(model_id)
    processor = CLIPProcessor.from_pretrained(model_id)
    model.eval()
    return model, processor

st.set_page_config(page_title="Fashion Classifier", page_icon="👕")
st.title("👕 Fashion & Clothing Classifier")
st.write("Upload any real-world clothing or footwear photo.")

uploaded_file = st.file_uploader("Choose an image...", type=["jpg", "jpeg", "png", "webp"])

if uploaded_file is not None:
    image = Image.open(uploaded_file).convert("RGB")
    st.image(image, caption="Uploaded Image", use_container_width=True)

    model, processor = load_model()
    inputs = processor(text=CLASSES, images=image, return_tensors="pt", padding=True)

    with torch.no_grad():
        outputs = model(**inputs)
        probs = outputs.logits_per_image.softmax(dim=1)[0]
        top3_prob, top3_idx = torch.topk(probs, 3)

    st.subheader("Top 3 Predictions")
    for prob, idx in zip(top3_prob, top3_idx):
        st.write(f"**{LABELS[idx.item()]}** — {prob.item() * 100:.1f}%")
        st.progress(float(prob.item()))
