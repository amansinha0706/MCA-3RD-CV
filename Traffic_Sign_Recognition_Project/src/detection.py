from pathlib import Path
import cv2
import numpy as np
import joblib
from src.data import preprocess_image
from src.classical import extract_features

def candidate_boxes(image_bgr):
    """Find red/blue sign-like regions using colour masks and contour geometry."""
    hsv = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2HSV)
    red1 = cv2.inRange(hsv, (0, 65, 45), (12, 255, 255))
    red2 = cv2.inRange(hsv, (168, 65, 45), (180, 255, 255))
    blue = cv2.inRange(hsv, (90, 65, 45), (140, 255, 255))
    mask = cv2.bitwise_or(cv2.bitwise_or(red1, red2), blue)
    kernel = np.ones((5, 5), np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    h, w = image_bgr.shape[:2]
    boxes = []
    for contour in contours:
        area = cv2.contourArea(contour)
        if area < max(120, 0.00015 * h * w):
            continue
        x, y, bw, bh = cv2.boundingRect(contour)
        ratio = bw / float(bh)
        if 0.65 <= ratio <= 1.35 and bw >= 18 and bh >= 18:
            boxes.append((x, y, bw, bh))
    return boxes

def detect_and_classify(image_path, model_path="models/hog_colour_svm.joblib", output_path="results/detection_output.jpg"):
    model = joblib.load(model_path)
    image = cv2.imread(str(image_path))
    if image is None:
        raise FileNotFoundError(f"Cannot read image: {image_path}")
    boxes = candidate_boxes(image)
    for x, y, w, h in boxes:
        crop = image[y:y+h, x:x+w]
        rgb = preprocess_image(crop)
        feat = extract_features(np.asarray([rgb]), use_colour=True)
        label = int(model.predict(feat)[0])
        cv2.rectangle(image, (x, y), (x+w, y+h), (0, 255, 0), 2)
        cv2.putText(image, f"Class {label}", (x, max(20, y-8)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 0), 2)
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(output_path), image)
    print(f"Found {len(boxes)} candidate region(s). Saved: {output_path}")
    return output_path
