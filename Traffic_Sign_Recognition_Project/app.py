## http://10.125.170.95:8502/

import streamlit as st
import tempfile
from pathlib import Path
from PIL import Image
import numpy as np
import cv2
import joblib
import torch
from src.data import preprocess_image
from src.classical import extract_features
from src.cnn import SmallCNN
from src.detection import candidate_boxes

st.set_page_config(page_title="Traffic Sign Recognition", page_icon="🚦", layout="centered")
st.title("🚦 Traffic Sign Recognition")
st.write("Compare HOG-based classifiers and a CNN trained on GTSRB.")
mode = st.radio("Choose operation", ["Classify one sign", "Detect signs in a road image"])
model_name = st.selectbox("Model", ["hog_svm", "hog_knn", "hog_colour_svm", "cnn"])
upload = st.file_uploader("Upload an image", type=["png", "jpg", "jpeg", "ppm"])

if upload:
    pil = Image.open(upload).convert("RGB")
    st.image(pil, caption="Uploaded image", use_container_width=True)
    rgb = np.array(pil)
    if st.button("Run recognition"):
        if mode == "Classify one sign":
            if model_name == "cnn":
                ckpt_path = Path("models/cnn.pth")
                if not ckpt_path.exists():
                    st.error("CNN model not found. Run python train.py first.")
                else:
                    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
                    ckpt = torch.load(ckpt_path, map_location=device)
                    classes = ckpt["classes"]
                    model = SmallCNN(len(classes)).to(device)
                    model.load_state_dict(ckpt["state_dict"]); model.eval()
                    arr = preprocess_image(cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
                    x = torch.from_numpy(arr.copy()).permute(2,0,1).float().unsqueeze(0)/255.0
                    with torch.no_grad():
                        idx = int(model(x.to(device)).argmax(1).item())
                    st.success(f"Predicted class: {classes[idx]}")
            else:
                path = Path("models") / f"{model_name}.joblib"
                if not path.exists():
                    st.error("Model not found. Run python train.py first.")
                else:
                    model = joblib.load(path)
                    bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
                    arr = preprocess_image(bgr)
                    feats = extract_features(np.asarray([arr]), model_name == "hog_colour_svm")
                    st.success(f"Predicted class: {int(model.predict(feats)[0])}")
        else:
            bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
            boxes = candidate_boxes(bgr)
            for x, y, w, h in boxes:
                cv2.rectangle(bgr, (x,y), (x+w,y+h), (0,255,0), 2)
            st.image(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB), caption=f"{len(boxes)} candidate sign region(s)", use_container_width=True)
            st.info("Candidate regions are outlined. For classification of each region, use the command-line detect.py demo with the trained HOG+colour SVM.")
