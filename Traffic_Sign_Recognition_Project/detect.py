import argparse
from src.detection import detect_and_classify

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("image", help="Path to a full road image")
    parser.add_argument("--model", default="models/hog_colour_svm.joblib")
    parser.add_argument("--output", default="results/detection_output.jpg")
    args = parser.parse_args()
    detect_and_classify(args.image, args.model, args.output)
