import argparse
import cv2
import joblib
import numpy as np
import torch
from src.data import preprocess_image
from src.classical import extract_features
from src.cnn import SmallCNN

def main():
    p = argparse.ArgumentParser()
    p.add_argument("image", help="Path to a single traffic-sign image")
    p.add_argument("--model", choices=["hog_svm", "hog_knn", "hog_colour_svm", "cnn"], default="hog_colour_svm")
    args = p.parse_args()
    image = cv2.imread(args.image)
    if image is None:
        raise FileNotFoundError(args.image)
    rgb = preprocess_image(image)
    if args.model == "cnn":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        ckpt = torch.load("models/cnn.pth", map_location=device)
        classes = ckpt["classes"]
        model = SmallCNN(len(classes)).to(device)
        model.load_state_dict(ckpt["state_dict"]); model.eval()
        x = torch.from_numpy(rgb.copy()).permute(2,0,1).float().unsqueeze(0) / 255.0
        with torch.no_grad():
            idx = int(model(x.to(device)).argmax(1).item())
        print(f"Predicted class: {classes[idx]}")
    else:
        model = joblib.load(f"models/{args.model}.joblib")
        feat = extract_features(np.asarray([rgb]), args.model == "hog_colour_svm")
        print(f"Predicted class: {int(model.predict(feat)[0])}")

if __name__ == "__main__":
    main()
