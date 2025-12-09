import streamlit as st
import torch
import torch.nn as nn
from torchvision import models, transforms
from PIL import Image

# ================================
# اضبط المسارات هنا على جهازك المحلي
# ================================
# مثال لو بتشغل Streamlit على ويندوز: غيّرها للمسارات عندك
CLASS_NAMES_PATH = r"C:\Users\Dell\Desktop\projects python\computer vision\class_names_plant.txt"
MODEL_PATH = r"C:\Users\Dell\Desktop\projects python\computer vision\best_model_plant.pth"

# ================================
# Load class names
# ================================
with open(CLASS_NAMES_PATH, "r") as f:
    class_names = [line.strip() for line in f.readlines()]

num_classes = len(class_names)

# ================================
# Build same model used in training
# ================================
def create_model(num_classes):
    base_model = models.resnet50(weights=models.ResNet50_Weights.IMAGENET1K_V1)

    # Freeze layers initially (weights already trained)
    for param in base_model.parameters():
        param.requires_grad = False

    in_features = base_model.fc.in_features
    base_model.fc = nn.Sequential(
        nn.Linear(in_features, 1024),
        nn.BatchNorm1d(1024),
        nn.ReLU(),
        nn.Dropout(0.5),

        nn.Linear(1024, 512),
        nn.BatchNorm1d(512),
        nn.ReLU(),
        nn.Dropout(0.3),

        nn.Linear(512, num_classes)
    )

    return base_model

# ================================
# Load model and weights (map to cpu for streamlit except you have GPU)
# ================================
model = create_model(num_classes)
model.load_state_dict(torch.load(MODEL_PATH, map_location="cpu"))
model.eval()

# ================================
# Image preprocessing
# ================================
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406],
                         [0.229, 0.224, 0.225])
])

# ================================
# Streamlit UI
# ================================
st.set_page_config(page_title="Plant Disease Detection", layout="centered")
st.title("Plant Disease Detection – كشف أمراض النباتات")

st.subheader("Team Members")
team_members = [
    "Abdulrahman Adel Ramadan Saeed",
    "Ismail Naeem Ismail Al-Bahrawi",
    "Abdullah Hisham Muhammad Khater",
    "Ali Muhammad Abdul Salam Abdul Moneim",
    "Ahmed Abdel Basset Mostafa Ibrahim",
    "Mohamed Ahmed Morsi Ali"
]
for member in team_members:
    st.text(member)

st.header("Upload an Image of a Plant Leaf")
uploaded_file = st.file_uploader("Choose an image file", type=["jpg", "jpeg", "png"])

if uploaded_file is not None:
    st.image(uploaded_file, caption="Uploaded Image", use_column_width=True)

    img = Image.open(uploaded_file).convert("RGB")
    img_tensor = transform(img).unsqueeze(0)  # add batch dim

    with torch.no_grad():
        outputs = model(img_tensor)
        probs = torch.softmax(outputs, dim=1)
        confidence, predicted_idx = torch.max(probs, dim=1)

    predicted_class = class_names[predicted_idx.item()]
    confidence_score = confidence.item() * 100

    st.success(f"Predicted Class: {predicted_class}")
    st.write(f"Confidence Score: {confidence_score:.2f}%")

    # Optional: show top-3 predictions
    topk = torch.topk(probs, k=min(3, probs.size(1)))
    st.write("Top predictions:")
    for i in range(topk.values.size(1)):
        cls_idx = topk.indices[0, i].item()
        cls_prob = topk.values[0, i].item() * 100
        st.write(f"- {class_names[cls_idx]}: {cls_prob:.2f}%")
